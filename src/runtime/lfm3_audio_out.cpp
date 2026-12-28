#include "loom/lfm3_audio_out.hpp"
#include "loom/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#if defined(LOOM_HAS_HIP)
#include <hip/hip_runtime.h>
#endif

namespace loom {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void write_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void write_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

Status read_tensor_raw_bf16(const LoomContainer& aloom, const std::string& name, std::vector<uint16_t>& out) {
    const WeightTensor* wt = aloom.find(name);
    if (!wt || !wt->device_ptr || wt->desc.dtype != DType::BF16) {
        return Status::error(StatusCode::InvalidArg, "missing BF16 audio_out tensor: " + name);
    }
    size_t n = 0;
    if (Status st = wt->desc.numel(n); !st) return st;
    out.resize(n);
#if defined(LOOM_HAS_HIP)
    if (hipMemcpy(out.data(), wt->device_ptr, n * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "hipMemcpy D2H failed for " + name);
    }
#else
    std::memcpy(out.data(), wt->device_ptr, n * sizeof(uint16_t));
#endif
    return Status::ok();
}

Status read_tensor_f32(const LoomContainer& aloom, const std::string& name, std::vector<float>& out) {
    const WeightTensor* wt = aloom.find(name);
    if (!wt || !wt->device_ptr) {
        return Status::error(StatusCode::InvalidArg, "missing audio_out tensor: " + name);
    }
    size_t n = 0;
    if (Status st = wt->desc.numel(n); !st) return st;
    out.resize(n);
    if (wt->desc.dtype == DType::FP32) {
#if defined(LOOM_HAS_HIP)
        if (hipMemcpy(out.data(), wt->device_ptr, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "hipMemcpy D2H failed for " + name);
        }
#else
        std::memcpy(out.data(), wt->device_ptr, n * sizeof(float));
#endif
        return Status::ok();
    }
    if (wt->desc.dtype == DType::BF16) {
        std::vector<uint16_t> tmp;
        if (Status st = read_tensor_raw_bf16(aloom, name, tmp); !st) return st;
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(tmp[i]);
        return Status::ok();
    }
    return Status::error(StatusCode::Unsupported, "unsupported dtype for audio_out tensor: " + name);
}

void build_rope_1d_bf16(int M, int head_dim, double rope_theta,
                        std::vector<uint16_t>& out_cos, std::vector<uint16_t>& out_sin) {
    const int half = head_dim / 2;
    out_cos.resize(static_cast<size_t>(M) * half);
    out_sin.resize(static_cast<size_t>(M) * half);
    std::vector<double> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            1.0 / std::pow(rope_theta, static_cast<double>(2 * i) / static_cast<double>(head_dim));
    }
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(m) * inv_freq[static_cast<size_t>(i)];
            out_cos[static_cast<size_t>(m) * half + i] = f32_to_bf16_rn(static_cast<float>(std::cos(ang)));
            out_sin[static_cast<size_t>(m) * half + i] = f32_to_bf16_rn(static_cast<float>(std::sin(ang)));
        }
    }
}

void rmsnorm_f32(const float* x, const float* w, int n, double eps, float* out) {
    double sq = 0.0;
    for (int i = 0; i < n; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

// Builds the 3-layer bidirectional LFM3 depth decoder trunk on GPU.
// Input: x [12, 1024] BF16 (already depth_linear(h) + mask/code embed).
// Output: out [12, 1024] BF16.
Status build_depth_trunk_graph(
    const OpsetRegistry& opset,
    const Lfm3AudioOutConfig& cfg,
    const LoomContainer& aloom,
    void* d_x, void* d_pos, void* d_cos, void* d_sin,
    Graph& out_graph, std::vector<std::pair<uint32_t, void*>>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    const int64_t M = cfg.num_codebooks;
    const int64_t H = cfg.depth_hidden_size;
    const int64_t HQ = cfg.depth_num_heads;
    const int64_t HKV = cfg.depth_num_kv_heads;
    const int64_t D = H / HQ;

    auto bind_in = [&](const std::string& name, const TensorDesc& td, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, td, tid); !st) return st;
        out_binds.push_back({next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& tid) -> Status {
        const WeightTensor* wt = aloom.find(name);
        if (!wt) return Status::error(StatusCode::InvalidArg, "missing depth weight: " + name);
        return bind_in(name, wt->desc, wt->device_ptr, tid);
    };
    auto emit1 = [&](const char* op, const std::vector<uint32_t>& ins, const AttrMap& a, uint32_t& out) -> Status {
        std::vector<uint32_t> outs;
        if (Status st = gb.add_node("core", op, ins, 1, a, {}, outs); !st) return st;
        out = outs[0];
        return Status::ok();
    };
    auto view = [&](uint32_t x, const std::initializer_list<int64_t>& sh, uint32_t& out) -> Status {
        AttrMap va;
        va.set("shape", std::vector<int64_t>(sh));
        return emit1("reshape", {x}, va, out);
    };

    uint32_t x = 0, pos = 0, cos_t = 0, sin_t = 0;
    if (Status st = bind_in("x", TensorDesc::make_dense(DType::BF16, {M, H}), d_x, x); !st) return st;
    if (Status st = bind_in("pos", TensorDesc::make_dense(DType::INT32, {M}), d_pos, pos); !st) return st;
    if (Status st = bind_in("cos", TensorDesc::make_dense(DType::BF16, {M, D / 2}), d_cos, cos_t); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(DType::BF16, {M, D / 2}), d_sin, sin_t); !st) return st;

    AttrMap rms_a; rms_a.set("eps", cfg.depth_norm_eps);
    AttrMap rope_a; rope_a.set("head_dim", D); rope_a.set("interleaved", false);
    AttrMap sdpa_a; sdpa_a.set("causal", false); sdpa_a.set("scale", 0.0);

    for (int64_t li = 0; li < cfg.depth_num_layers; ++li) {
        const std::string p = "model.depth_decoder.model.layers." + std::to_string(li) + ".";
        uint32_t on_w = 0, qw = 0, kw = 0, vw = 0, ow = 0, gw = 0, qnw = 0, knw = 0;
        if (Status st = bind_w(p + "operator_norm.weight", on_w); !st) return st;
        if (Status st = bind_w(p + "self_attn.q_proj.weight", qw); !st) return st;
        if (Status st = bind_w(p + "self_attn.k_proj.weight", kw); !st) return st;
        if (Status st = bind_w(p + "self_attn.v_proj.weight", vw); !st) return st;
        if (Status st = bind_w(p + "self_attn.o_proj.weight", ow); !st) return st;
        if (Status st = bind_w(p + "self_attn.gate_proj.weight", gw); !st) return st;
        if (Status st = bind_w(p + "self_attn.q_norm.weight", qnw); !st) return st;
        if (Status st = bind_w(p + "self_attn.k_norm.weight", knw); !st) return st;

        uint32_t h = 0, q = 0, k = 0, v = 0, g_lin = 0, q3 = 0, k3 = 0, qn = 0, kn = 0;
        uint32_t qh = 0, kh = 0, vh = 0, ao = 0, g3 = 0, gm = 0, ao2 = 0, op_out = 0, x1 = 0;
        if (Status st = emit1("rmsnorm", {x, on_w}, rms_a, h); !st) return st;
        if (Status st = emit1("linear", {h, qw}, AttrMap{}, q); !st) return st;
        if (Status st = emit1("linear", {h, kw}, AttrMap{}, k); !st) return st;
        if (Status st = emit1("linear", {h, vw}, AttrMap{}, v); !st) return st;
        if (Status st = emit1("linear", {h, gw}, AttrMap{}, g_lin); !st) return st;
        if (Status st = view(q, {M * HQ, D}, q3); !st) return st;
        if (Status st = view(k, {M * HKV, D}, k3); !st) return st;
        if (Status st = emit1("rmsnorm", {q3, qnw}, rms_a, qn); !st) return st;
        if (Status st = emit1("rmsnorm", {k3, knw}, rms_a, kn); !st) return st;
        if (Status st = view(qn, {M, HQ, D}, qh); !st) return st;
        if (Status st = view(kn, {M, HKV, D}, kh); !st) return st;
        if (Status st = view(v, {M, HKV, D}, vh); !st) return st;
        std::vector<uint32_t> ro;
        if (Status st = gb.add_node("core", "rope", {qh, kh, cos_t, sin_t, pos}, 2, rope_a, {}, ro); !st) return st;
        if (Status st = emit1("sdpa", {ro[0], ro[1], vh}, sdpa_a, ao); !st) return st;
        if (Status st = view(g_lin, {M, HQ, 1}, g3); !st) return st;
        if (Status st = emit1("sigmoid_mul", {ao, g3}, AttrMap{}, gm); !st) return st;
        if (Status st = view(gm, {M, HQ * D}, ao2); !st) return st;
        if (Status st = emit1("linear", {ao2, ow}, AttrMap{}, op_out); !st) return st;
        if (Status st = emit1("add", {x, op_out}, AttrMap{}, x1); !st) return st;

        uint32_t fn_w = 0, w1 = 0, w2 = 0, w3 = 0, fh = 0, g = 0, u = 0, sm = 0, fo = 0;
        if (Status st = bind_w(p + "ffn_norm.weight", fn_w); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w1.weight", w1); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w2.weight", w2); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w3.weight", w3); !st) return st;
        if (Status st = emit1("rmsnorm", {x1, fn_w}, rms_a, fh); !st) return st;
        if (Status st = emit1("linear", {fh, w1}, AttrMap{}, g); !st) return st;
        if (Status st = emit1("linear", {fh, w3}, AttrMap{}, u); !st) return st;
        if (Status st = emit1("silu_mul", {g, u}, AttrMap{}, sm); !st) return st;
        if (Status st = emit1("linear", {sm, w2}, AttrMap{}, fo); !st) return st;
        if (Status st = emit1("add", {x1, fo}, AttrMap{}, x); !st) return st;
    }

    uint32_t en_w = 0, out_tid = 0;
    if (Status st = bind_w("model.depth_decoder.model.embedding_norm.weight", en_w); !st) return st;
    if (Status st = emit1("rmsnorm", {x, en_w}, rms_a, out_tid); !st) return st;
    if (Status st = gb.mark_output(out_tid, "depth_out"); !st) return st;
    return gb.finalize(out_graph);
}

// Builds the 8-layer LiquidCodec decoder LFM3 graph on GPU.
// Input: x [T, 512] BF16 (upsampled + from_quantizer projected).
// Output: spec [T, 1282] BF16 (log_mag || angle).
Status build_codec_decoder_graph(
    const OpsetRegistry& opset,
    const Lfm3AudioOutConfig& cfg,
    const LoomContainer& aloom,
    int T,
    void* d_x, void* d_pos, void* d_cos, void* d_sin,
    const std::vector<void*>& conv_states,
    Graph& out_graph, std::vector<std::pair<uint32_t, void*>>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    const int64_t M = T;
    const int64_t H = cfg.codec_hidden_size;
    const int64_t HQ = cfg.codec_num_heads;
    const int64_t HKV = cfg.codec_num_kv_heads;
    const int64_t D = H / HQ;

    auto bind_in = [&](const std::string& name, const TensorDesc& td, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, td, tid); !st) return st;
        out_binds.push_back({next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& tid) -> Status {
        const WeightTensor* wt = aloom.find(name);
        if (!wt) return Status::error(StatusCode::InvalidArg, "missing codec weight: " + name);
        return bind_in(name, wt->desc, wt->device_ptr, tid);
    };
    auto emit1 = [&](const char* op, const std::vector<uint32_t>& ins, const AttrMap& a, uint32_t& out) -> Status {
        std::vector<uint32_t> outs;
        if (Status st = gb.add_node("core", op, ins, 1, a, {}, outs); !st) return st;
        out = outs[0];
        return Status::ok();
    };
    auto view = [&](uint32_t x, const std::initializer_list<int64_t>& sh, uint32_t& out) -> Status {
        AttrMap va;
        va.set("shape", std::vector<int64_t>(sh));
        return emit1("reshape", {x}, va, out);
    };

    uint32_t x = 0, pos = 0, cos_t = 0, sin_t = 0;
    if (Status st = bind_in("x", TensorDesc::make_dense(DType::BF16, {M, H}), d_x, x); !st) return st;
    if (Status st = bind_in("pos", TensorDesc::make_dense(DType::INT32, {M}), d_pos, pos); !st) return st;
    if (Status st = bind_in("cos", TensorDesc::make_dense(DType::BF16, {M, D / 2}), d_cos, cos_t); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(DType::BF16, {M, D / 2}), d_sin, sin_t); !st) return st;

    AttrMap rms_a; rms_a.set("eps", cfg.codec_norm_eps);
    AttrMap rope_a; rope_a.set("head_dim", D); rope_a.set("interleaved", false);
    AttrMap sdpa_a;
    sdpa_a.set("scale", 1.0 / std::sqrt(static_cast<double>(D)));
    sdpa_a.set("sliding_window", cfg.codec_sliding_window);
    size_t c_idx = 0;

    for (int64_t li = 0; li < cfg.codec_num_layers; ++li) {
        const std::string p = "decoder.lfm.layers." + std::to_string(li) + ".";
        uint32_t on_w = 0, pon_w = 0, h = 0, op_out = 0;
        if (Status st = bind_w(p + "operator_norm.weight", on_w); !st) return st;
        if (Status st = bind_w(p + "post_operator_norm.weight", pon_w); !st) return st;
        if (Status st = emit1("rmsnorm", {x, on_w}, rms_a, h); !st) return st;

        if (!cfg.codec_layer_is_attn[static_cast<size_t>(li)]) {
            uint32_t iw = 0, cw = 0, ow = 0, cst = 0, in_p = 0, bg = 0, co = 0, cg = 0;
            if (Status st = bind_w(p + "conv.in_proj.weight", iw); !st) return st;
            if (Status st = bind_w(p + "conv.conv.weight", cw); !st) return st;
            if (Status st = bind_w(p + "conv.out_proj.weight", ow); !st) return st;
            if (Status st = bind_in(p + "conv_state", TensorDesc::make_dense(DType::BF16, {6, H}), conv_states[c_idx++], cst); !st) return st;
            if (Status st = emit1("linear", {h, iw}, AttrMap{}, in_p); !st) return st;
            AttrMap spa;
            spa.set("axis", int64_t{1});
            spa.set("sizes", std::vector<int64_t>{H, H, H});
            std::vector<uint32_t> sp;
            if (Status st = gb.add_node("core", "split_axis", {in_p}, 3, spa, {}, sp); !st) return st;
            if (Status st = emit1("mul", {sp[0], sp[2]}, AttrMap{}, bg); !st) return st;
            if (Status st = emit1("lfm3_shortconv", {bg, cw, cst, pos}, AttrMap{}, co); !st) return st;
            if (Status st = emit1("mul", {sp[1], co}, AttrMap{}, cg); !st) return st;
            if (Status st = emit1("linear", {cg, ow}, AttrMap{}, op_out); !st) return st;
        } else {
            uint32_t qw = 0, kw = 0, vw = 0, ow = 0, gw = 0, qnw = 0, knw = 0;
            if (Status st = bind_w(p + "self_attn.q_proj.weight", qw); !st) return st;
            if (Status st = bind_w(p + "self_attn.k_proj.weight", kw); !st) return st;
            if (Status st = bind_w(p + "self_attn.v_proj.weight", vw); !st) return st;
            if (Status st = bind_w(p + "self_attn.o_proj.weight", ow); !st) return st;
            if (Status st = bind_w(p + "self_attn.gate_proj.weight", gw); !st) return st;
            if (Status st = bind_w(p + "self_attn.q_norm.weight", qnw); !st) return st;
            if (Status st = bind_w(p + "self_attn.k_norm.weight", knw); !st) return st;

            uint32_t q = 0, k = 0, v = 0, g_lin = 0, q3 = 0, k3 = 0, qn = 0, kn = 0;
            uint32_t qh = 0, kh = 0, vh = 0, ao = 0, g3 = 0, gm = 0, ao2 = 0;
            if (Status st = emit1("linear", {h, qw}, AttrMap{}, q); !st) return st;
            if (Status st = emit1("linear", {h, kw}, AttrMap{}, k); !st) return st;
            if (Status st = emit1("linear", {h, vw}, AttrMap{}, v); !st) return st;
            if (Status st = emit1("linear", {h, gw}, AttrMap{}, g_lin); !st) return st;
            if (Status st = view(q, {M * HQ, D}, q3); !st) return st;
            if (Status st = view(k, {M * HKV, D}, k3); !st) return st;
            if (Status st = emit1("rmsnorm", {q3, qnw}, rms_a, qn); !st) return st;
            if (Status st = emit1("rmsnorm", {k3, knw}, rms_a, kn); !st) return st;
            if (Status st = view(qn, {M, HQ, D}, qh); !st) return st;
            if (Status st = view(kn, {M, HKV, D}, kh); !st) return st;
            if (Status st = view(v, {M, HKV, D}, vh); !st) return st;
            std::vector<uint32_t> ro;
            if (Status st = gb.add_node("core", "rope", {qh, kh, cos_t, sin_t, pos}, 2, rope_a, {}, ro); !st) return st;
            if (Status st = emit1("lfm3_audio_sdpa", {ro[0], ro[1], vh}, sdpa_a, ao); !st) return st;
            if (Status st = view(g_lin, {M, HQ, 1}, g3); !st) return st;
            if (Status st = emit1("sigmoid_mul", {ao, g3}, AttrMap{}, gm); !st) return st;
            if (Status st = view(gm, {M, HQ * D}, ao2); !st) return st;
            if (Status st = emit1("linear", {ao2, ow}, AttrMap{}, op_out); !st) return st;
        }
        uint32_t opn = 0, x1 = 0;
        if (Status st = emit1("rmsnorm", {op_out, pon_w}, rms_a, opn); !st) return st;
        if (Status st = emit1("add", {x, opn}, AttrMap{}, x1); !st) return st;

        uint32_t fn_w = 0, pfn_w = 0, w1 = 0, w2 = 0, w3 = 0, fh = 0, g = 0, u = 0, sm = 0, fo = 0, fon = 0;
        if (Status st = bind_w(p + "ffn_norm.weight", fn_w); !st) return st;
        if (Status st = bind_w(p + "post_ffn_norm.weight", pfn_w); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w1.weight", w1); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w2.weight", w2); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w3.weight", w3); !st) return st;
        if (Status st = emit1("rmsnorm", {x1, fn_w}, rms_a, fh); !st) return st;
        if (Status st = emit1("linear", {fh, w1}, AttrMap{}, g); !st) return st;
        if (Status st = emit1("linear", {fh, w3}, AttrMap{}, u); !st) return st;
        if (Status st = emit1("silu_mul", {g, u}, AttrMap{}, sm); !st) return st;
        if (Status st = emit1("linear", {sm, w2}, AttrMap{}, fo); !st) return st;
        if (Status st = emit1("rmsnorm", {fo, pfn_w}, rms_a, fon); !st) return st;
        if (Status st = emit1("add", {x1, fon}, AttrMap{}, x); !st) return st;
    }

    uint32_t en_w = 0, lw = 0, lb = 0, xn = 0, lo = 0, spec = 0;
    if (Status st = bind_w("decoder.lfm.embedding_norm.weight", en_w); !st) return st;
    if (Status st = bind_w("decoder.lin.weight", lw); !st) return st;
    if (Status st = bind_w("decoder.lin.bias", lb); !st) return st;
    if (Status st = emit1("rmsnorm", {x, en_w}, rms_a, xn); !st) return st;
    if (Status st = emit1("linear", {xn, lw}, AttrMap{}, lo); !st) return st;
    if (Status st = emit1("bias_add", {lo, lb}, AttrMap{}, spec); !st) return st;
    if (Status st = gb.mark_output(spec, "spec"); !st) return st;
    return gb.finalize(out_graph);
}

} // namespace

Status Lfm3AudioOutConfig::from_loom(const LoomContainer& aloom, Lfm3AudioOutConfig& out) {
    out = Lfm3AudioOutConfig{};
    const auto& m = aloom.meta();
    auto get_i = [&](const char* k, int64_t def) -> int64_t {
        auto it = m.find(k);
        if (it == m.end()) return def;
        if (it->second.type == LoomMetaType::I64) return std::get<int64_t>(it->second.scalar);
        if (it->second.type == LoomMetaType::U64) return static_cast<int64_t>(std::get<uint64_t>(it->second.scalar));
        return def;
    };
    out.num_codebooks = get_i("audio.num_codebooks", 12);
    out.codebook_size = get_i("audio.codebook_size", 2017);
    out.audio_eos_code = get_i("audio.audio_eos_code", 2016);
    out.depth_hidden_size = get_i("audio.depth.hidden_size", 1024);
    out.depth_intermediate_size = get_i("audio.depth.intermediate_size", 2816);
    out.depth_num_layers = get_i("audio.depth.num_hidden_layers", 3);
    out.depth_num_heads = get_i("audio.depth.num_attention_heads", 32);
    out.depth_num_kv_heads = get_i("audio.depth.num_key_value_heads", 8);
    out.codec_sample_rate = get_i("audio.codec.sample_rate", 24000);
    out.codec_frame_samples = get_i("audio.codec.frame_samples", 1920);
    out.codec_frame_stack = get_i("audio.codec.stft_frame_stack", 6);
    out.codec_n_fft = get_i("audio.codec.stft_n_fft", 1280);
    out.codec_hop_length = get_i("audio.codec.stft_hop_length", 320);
    out.codec_win_length = get_i("audio.codec.stft_win_length", 1280);
    out.codec_sliding_window = get_i("audio.codec.decoder_window", 30);

    static const uint8_t kCodecTypes[8] = {0, 0, 1, 0, 1, 0, 1, 0};
    out.codec_layer_is_attn.assign(kCodecTypes, kCodecTypes + 8);
    return Status::ok();
}

std::vector<uint8_t> encode_wav_pcm16(const float* pcm, size_t num_samples, int sample_rate) {
    const uint32_t data_bytes = static_cast<uint32_t>(num_samples * 2u);
    std::vector<uint8_t> w;
    w.reserve(44u + data_bytes);
    w.insert(w.end(), {'R', 'I', 'F', 'F'});
    write_u32_le(w, 36u + data_bytes);
    w.insert(w.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
    write_u32_le(w, 16u);
    write_u16_le(w, 1u);
    write_u16_le(w, 1u);
    write_u32_le(w, static_cast<uint32_t>(sample_rate));
    write_u32_le(w, static_cast<uint32_t>(sample_rate * 2));
    write_u16_le(w, 2u);
    write_u16_le(w, 16u);
    w.insert(w.end(), {'d', 'a', 't', 'a'});
    write_u32_le(w, data_bytes);
    for (size_t i = 0; i < num_samples; ++i) {
        const float s = std::clamp(pcm[i], -1.0f, 1.0f);
        const int16_t v = static_cast<int16_t>(std::llround(s * 32767.0f));
        write_u16_le(w, static_cast<uint16_t>(v));
    }
    return w;
}

Lfm3AudioOutputRunner::~Lfm3AudioOutputRunner() {
#if defined(LOOM_HAS_HIP)
    if (stream_) {
        (void)hipStreamDestroy(static_cast<hipStream_t>(stream_));
        stream_ = nullptr;
    }
#endif
}

Status Lfm3AudioOutputRunner::init(
    const LoomContainer& aloom,
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    const std::string& target_arch,
    int device_index) {
    if (Status st = Lfm3AudioOutConfig::from_loom(aloom, cfg_); !st) return st;
    if (!aloom.find("model.depth_decoder.depth_linear.weight") ||
        !aloom.find("decoder.istft.window")) {
        return Status::error(StatusCode::Unsupported, ".aloom is missing depth_decoder or LiquidCodec decoder weights");
    }
    if (Status st = read_tensor_raw_bf16(aloom, "model.codebook_embedding.weight", codebook_emb_bf16_); !st) return st;
    if (Status st = read_tensor_f32(aloom, "model.depth_decoder.mask_embedding", mask_emb_f32_); !st) return st;
    if (Status st = read_tensor_f32(aloom, "model.depth_decoder.depth_linear.bias", depth_lin_b_f32_); !st) return st;
    depth_emb_f32_.resize(static_cast<size_t>(cfg_.num_codebooks));
    depth_norm_f32_.resize(static_cast<size_t>(cfg_.num_codebooks));
    for (int64_t q = 0; q < cfg_.num_codebooks; ++q) {
        const std::string p = "model.depth_decoder.depth_embeddings." + std::to_string(q) + ".";
        if (Status st = read_tensor_f32(aloom, p + "embedding.weight", depth_emb_f32_[static_cast<size_t>(q)]); !st) return st;
        if (Status st = read_tensor_f32(aloom, p + "embedding_norm.weight", depth_norm_f32_[static_cast<size_t>(q)]); !st) return st;
    }
    if (Status st = read_tensor_f32(aloom, "quantizer.project_out.weight", q_proj_out_w_); !st) return st;
    if (Status st = read_tensor_f32(aloom, "quantizer.project_out.bias", q_proj_out_b_); !st) return st;
    if (Status st = read_tensor_f32(aloom, "from_quantizer.weight", from_q_w_); !st) return st;
    if (Status st = read_tensor_f32(aloom, "from_quantizer.bias", from_q_b_); !st) return st;
    if (Status st = read_tensor_f32(aloom, "decoder.istft.window", istft_win_); !st) return st;

    aloom_ = &aloom;
    opset_ = &opset;
    kernels_ = &kernels;
    target_arch_ = target_arch;
    dev_idx_ = device_index;
    ready_ = true;
    return Status::ok();
}

Status Lfm3AudioOutputRunner::depth_forward(
    const uint16_t* h_last_bf16,
    const int32_t* codes,
    const uint8_t* masked,
    std::vector<float>& out_logits) {
#if !defined(LOOM_HAS_HIP)
    (void)h_last_bf16; (void)codes; (void)masked; (void)out_logits;
    return Status::error(StatusCode::Unsupported, "requires HIP");
#else
    if (!ready_ || !aloom_ || !opset_ || !kernels_) {
        return Status::error(StatusCode::InvalidArg, "Lfm3AudioOutputRunner not initialized");
    }
    if (dev_idx_ >= 0 && hipSetDevice(dev_idx_) != hipSuccess) return Status::error(StatusCode::BackendError, "hipSetDevice failed");
    if (!stream_) {
        hipStream_t st = nullptr;
        if (hipStreamCreate(&st) != hipSuccess) return Status::error(StatusCode::BackendError, "hipStreamCreate failed");
        stream_ = st;
    }

    const int M = static_cast<int>(cfg_.num_codebooks);
    const int H = static_cast<int>(cfg_.depth_hidden_size);
    const int V = static_cast<int>(cfg_.codebook_size);
    const int D = H / static_cast<int>(cfg_.depth_num_heads);
    const int TH = static_cast<int>(cfg_.text_hidden_size);

    // 1. Run depth_linear on GPU: h_last [1, 2048] -> [1, 12*1024] -> reshape [12, 1024].
    void *d_h = nullptr, *d_dl = nullptr, *d_x = nullptr, *d_pos = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_out = nullptr;
    auto cleanup = [&]() {
        if (d_h) (void)hipFree(d_h);
        if (d_dl) (void)hipFree(d_dl);
        if (d_x) (void)hipFree(d_x);
        if (d_pos) (void)hipFree(d_pos);
        if (d_cos) (void)hipFree(d_cos);
        if (d_sin) (void)hipFree(d_sin);
        if (d_out) (void)hipFree(d_out);
    };
    const size_t x_bytes = static_cast<size_t>(M) * H * sizeof(uint16_t);
    if (hipMalloc(&d_h, static_cast<size_t>(TH) * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&d_dl, x_bytes) != hipSuccess ||
        hipMalloc(&d_x, x_bytes) != hipSuccess ||
        hipMalloc(&d_pos, static_cast<size_t>(M) * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_cos, static_cast<size_t>(M) * (D / 2) * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&d_sin, static_cast<size_t>(M) * (D / 2) * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&d_out, x_bytes) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::OutOfMemory, "failed allocating depth decoder buffers");
    }
    if (hipMemcpy(d_h, h_last_bf16, static_cast<size_t>(TH) * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "depth h H2D failed");
    }

    {
        GraphBuilder gb(*opset_, "core", 2);
        uint32_t th = 0, tw = 0, tb = 0, o1 = 0, o2 = 0;
        if (Status st = gb.add_input("h", TensorDesc::make_dense(DType::BF16, {1, TH}), th); !st) { cleanup(); return st; }
        const WeightTensor* w = aloom_->find("model.depth_decoder.depth_linear.weight");
        const WeightTensor* b = aloom_->find("model.depth_decoder.depth_linear.bias");
        if (Status st = gb.add_input("w", w->desc, tw); !st) { cleanup(); return st; }
        if (Status st = gb.add_input("b", b->desc, tb); !st) { cleanup(); return st; }
        std::vector<uint32_t> v1, v2;
        if (Status st = gb.add_node("core", "linear", {th, tw}, 1, AttrMap{}, {}, v1); !st) { cleanup(); return st; }
        o1 = v1[0];
        if (Status st = gb.add_node("core", "bias_add", {o1, tb}, 1, AttrMap{}, {}, v2); !st) { cleanup(); return st; }
        o2 = v2[0];
        if (Status st = gb.mark_output(o2, "dl"); !st) { cleanup(); return st; }
        Graph dg;
        if (Status st = gb.finalize(dg); !st) { cleanup(); return st; }
        CompileOptions co; co.device = DeviceType::Hip; co.target_arch = target_arch_; co.enable_hip_graph = false;
        Executable dex;
        if (Status st = Executable::compile(dg, *opset_, *kernels_, co, dex); !st) { cleanup(); return st; }
        Bindings db(dex);
        if (Status st = db.set_input(0u, d_h); !st) { cleanup(); return st; }
        if (Status st = db.set_input(1u, w->device_ptr); !st) { cleanup(); return st; }
        if (Status st = db.set_input(2u, b->device_ptr); !st) { cleanup(); return st; }
        if (Status st = db.set_output(0u, d_dl); !st) { cleanup(); return st; }
        if (Status st = dex.run(db, static_cast<hipStream_t>(stream_)); !st) { cleanup(); return st; }
    }

    // 2. Add mask or code embeddings to depth_linear output.
    std::vector<uint16_t> hx(static_cast<size_t>(M) * H);
    if (hipStreamSynchronize(static_cast<hipStream_t>(stream_)) != hipSuccess ||
        hipMemcpy(hx.data(), d_dl, x_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "depth_linear D2H failed");
    }
    for (int q = 0; q < M; ++q) {
        const float* add = masked[q]
                               ? mask_emb_f32_.data()
                               : (depth_emb_f32_[static_cast<size_t>(q)].data() + static_cast<size_t>(codes[q]) * H);
        for (int h = 0; h < H; ++h) {
            hx[static_cast<size_t>(q) * H + h] =
                f32_to_bf16_rn(bf16_to_f32(hx[static_cast<size_t>(q) * H + h]) + add[h]);
        }
    }

    std::vector<int32_t> pos(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) pos[static_cast<size_t>(i)] = i;
    std::vector<uint16_t> hcos, hsin;
    build_rope_1d_bf16(M, D, cfg_.depth_rope_theta, hcos, hsin);
    if (hipMemcpy(d_x, hx.data(), x_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_pos, pos.data(), static_cast<size_t>(M) * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_cos, hcos.data(), hcos.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_sin, hsin.data(), hsin.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "depth trunk H2D failed");
    }

    // 3. Run 3-layer bidirectional LFM3 depth trunk.
    Graph tg;
    std::vector<std::pair<uint32_t, void*>> tbinds;
    if (Status st = build_depth_trunk_graph(*opset_, cfg_, *aloom_, d_x, d_pos, d_cos, d_sin, tg, tbinds); !st) {
        cleanup();
        return st;
    }
    CompileOptions co; co.device = DeviceType::Hip; co.target_arch = target_arch_; co.enable_hip_graph = false;
    Executable tex;
    if (Status st = Executable::compile(tg, *opset_, *kernels_, co, tex); !st) { cleanup(); return st; }
    Bindings tb(tex);
    for (const auto& bp : tbinds) {
        if (Status st = tb.set_input(bp.first, bp.second); !st) { cleanup(); return st; }
    }
    if (Status st = tb.set_output(0u, d_out); !st) { cleanup(); return st; }
    if (Status st = tex.run(tb, static_cast<hipStream_t>(stream_)); !st) { cleanup(); return st; }
    if (hipStreamSynchronize(static_cast<hipStream_t>(stream_)) != hipSuccess ||
        hipMemcpy(hx.data(), d_out, x_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "depth trunk D2H failed");
    }
    cleanup();

    // 4. Tied codebook output heads: embedding_norm(out[q]) @ embedding[q].T.
    out_logits.assign(static_cast<size_t>(M) * V, 0.0f);
    std::vector<float> row(static_cast<size_t>(H)), norm_row(static_cast<size_t>(H));
    for (int q = 0; q < M; ++q) {
        for (int h = 0; h < H; ++h) row[static_cast<size_t>(h)] = bf16_to_f32(hx[static_cast<size_t>(q) * H + h]);
        rmsnorm_f32(row.data(), depth_norm_f32_[static_cast<size_t>(q)].data(), H, cfg_.depth_norm_eps, norm_row.data());
        const float* ew = depth_emb_f32_[static_cast<size_t>(q)].data();
        float* lo = out_logits.data() + static_cast<size_t>(q) * V;
        for (int v = 0; v < V; ++v) {
            const float* e = ew + static_cast<size_t>(v) * H;
            float acc = 0.0f;
            for (int h = 0; h < H; ++h) acc += norm_row[static_cast<size_t>(h)] * e[h];
            lo[v] = acc;
        }
    }
    return Status::ok();
#endif
}

Status Lfm3AudioOutputRunner::sample_frame(
    const uint16_t* h_last_bf16,
    std::vector<int32_t>& out_codes,
    bool greedy,
    float temperature,
    int top_k,
    float repetition_penalty,
    const int32_t* history,
    int history_frames) {
    const int M = static_cast<int>(cfg_.num_codebooks);
    const int V = static_cast<int>(cfg_.codebook_size);
    out_codes.assign(static_cast<size_t>(M), 0);
    std::vector<uint8_t> masked(static_cast<size_t>(M), 1u);
    std::vector<float> logits;

    thread_local std::mt19937 rng(std::random_device{}());
    std::vector<int> order(static_cast<size_t>(M));
    std::iota(order.begin(), order.end(), 0);
    if (!greedy) {
        std::shuffle(order.begin(), order.end(), rng);
    }

    const float inv_temp = (temperature > 1e-5f) ? (1.0f / temperature) : 1.0f;
    std::vector<std::pair<float, int>> cand;
    cand.reserve(static_cast<size_t>(V));

    // 3-pass MaskGIT schedule [4, 4, 4].
    for (int pass = 0; pass < 3; ++pass) {
        if (Status st = depth_forward(h_last_bf16, out_codes.data(), masked.data(), logits); !st) return st;
        const int s = pass * 4;
        const int e = std::min(M, s + 4);
        for (int idx = s; idx < e; ++idx) {
            const int q = order[static_cast<size_t>(idx)];
            float* lo = logits.data() + static_cast<size_t>(q) * V;
            // Apply HuggingFace repetition penalty once per unique token seen in this codebook's history.
            if (repetition_penalty > 1.0f && history && history_frames > 0) {
                std::vector<uint8_t> seen(static_cast<size_t>(V), 0u);
                for (int f = 0; f < history_frames; ++f) {
                    const int c = history[f * M + q];
                    if (c >= 0 && c < V && !seen[static_cast<size_t>(c)]) {
                        seen[static_cast<size_t>(c)] = 1u;
                        lo[c] = (lo[c] > 0.0f) ? (lo[c] / repetition_penalty) : (lo[c] * repetition_penalty);
                    }
                }
            }
            if (greedy || temperature <= 1e-5f) {
                int best = 0;
                float best_v = lo[0];
                for (int v = 1; v < V; ++v) {
                    if (lo[v] > best_v) { best_v = lo[v]; best = v; }
                }
                out_codes[static_cast<size_t>(q)] = best;
            } else {
                cand.clear();
                for (int v = 0; v < V; ++v) cand.push_back({lo[v] * inv_temp, v});
                const int k = std::min(top_k > 0 ? top_k : V, V);
                std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                const float mx = cand[0].first;
                double sum = 0.0;
                for (int i = 0; i < k; ++i) sum += std::exp(static_cast<double>(cand[i].first - mx));
                std::uniform_real_distribution<double> uni(0.0, sum);
                double r = uni(rng);
                int pick = cand[0].second;
                for (int i = 0; i < k; ++i) {
                    r -= std::exp(static_cast<double>(cand[i].first - mx));
                    if (r <= 0.0) { pick = cand[i].second; break; }
                }
                out_codes[static_cast<size_t>(q)] = pick;
            }
            masked[static_cast<size_t>(q)] = 0u;
        }
    }
    return Status::ok();
}

Status Lfm3AudioOutputRunner::embed_frame_codes(
    const int32_t* codes,
    std::vector<uint16_t>& out_emb_bf16) const {
    if (!ready_) return Status::error(StatusCode::InvalidArg, "Lfm3AudioOutputRunner not initialized");
    const int M = static_cast<int>(cfg_.num_codebooks);
    const int V = static_cast<int>(cfg_.codebook_size);
    const int TH = static_cast<int>(cfg_.text_hidden_size);
    std::vector<float> acc(static_cast<size_t>(TH), 0.0f);
    for (int q = 0; q < M; ++q) {
        const int c = codes[q];
        if (c < 0 || c >= V) return Status::error(StatusCode::InvalidArg, "audio code out of range");
        const uint16_t* row = codebook_emb_bf16_.data() + (static_cast<size_t>(q) * V + c) * TH;
        for (int h = 0; h < TH; ++h) acc[static_cast<size_t>(h)] += bf16_to_f32(row[h]);
    }
    out_emb_bf16.resize(static_cast<size_t>(TH));
    for (int h = 0; h < TH; ++h) out_emb_bf16[static_cast<size_t>(h)] = f32_to_bf16_rn(acc[static_cast<size_t>(h)]);
    return Status::ok();
}

Status Lfm3AudioOutputRunner::decode_codes_to_pcm(
    const int32_t* codes,
    int num_frames,
    std::vector<float>& out_pcm) {
#if !defined(LOOM_HAS_HIP)
    (void)codes; (void)num_frames; (void)out_pcm;
    return Status::error(StatusCode::Unsupported, "requires HIP");
#else
    if (!ready_ || !aloom_ || !opset_ || !kernels_) {
        return Status::error(StatusCode::InvalidArg, "Lfm3AudioOutputRunner not initialized");
    }
    if (num_frames <= 0) { out_pcm.clear(); return Status::ok(); }
    if (dev_idx_ >= 0 && hipSetDevice(dev_idx_) != hipSuccess) return Status::error(StatusCode::BackendError, "hipSetDevice failed");
    if (!stream_) {
        hipStream_t st = nullptr;
        if (hipStreamCreate(&st) != hipSuccess) return Status::error(StatusCode::BackendError, "hipStreamCreate failed");
        stream_ = st;
    }

    // 1. FSQ decode: levels [8, 7, 6, 6], basis = [1, 8, 56, 336], 12 codebooks -> 48 dims.
    const int levels[4] = {8, 7, 6, 6};
    const int basis[4] = {1, 8, 56, 336};
    const int Q = static_cast<int>(cfg_.num_codebooks);
    const int stack = static_cast<int>(cfg_.codec_frame_stack);
    const int T = num_frames * stack;
    const int H = static_cast<int>(cfg_.codec_hidden_size);
    const int D = H / static_cast<int>(cfg_.codec_num_heads);
    const int spec_dim = static_cast<int>(cfg_.codec_n_fft) + 2;  // 1282 = 2 * 641

    std::vector<uint16_t> h_in(static_cast<size_t>(T) * H);
    float fsq[48], qemb[256];
    for (int f = 0; f < num_frames; ++f) {
        for (int q = 0; q < Q; ++q) {
            const int idx = std::clamp(codes[f * Q + q], 0, 2015);
            for (int k = 0; k < 4; ++k) {
                const int hw = levels[k] / 2;
                const int d = (idx / basis[k]) % levels[k];
                fsq[q * 4 + k] = static_cast<float>(d - hw) / static_cast<float>(hw);
            }
        }
        // quantizer.project_out: 48 -> 256
        for (int o = 0; o < 256; ++o) {
            float acc = q_proj_out_b_[static_cast<size_t>(o)];
            const float* w = q_proj_out_w_.data() + static_cast<size_t>(o) * 48;
            for (int i = 0; i < 48; ++i) acc += w[i] * fsq[i];
            qemb[o] = acc;
        }
        // from_quantizer: 256 -> 512, nearest-exact upsampled 6x.
        for (int o = 0; o < H; ++o) {
            float acc = from_q_b_[static_cast<size_t>(o)];
            const float* w = from_q_w_.data() + static_cast<size_t>(o) * 256;
            for (int i = 0; i < 256; ++i) acc += w[i] * qemb[i];
            const uint16_t b = f32_to_bf16_rn(acc);
            for (int s = 0; s < stack; ++s) {
                h_in[static_cast<size_t>(f * stack + s) * H + o] = b;
            }
        }
    }

    // 2. Run 8-layer LiquidCodec LFM3 decoder on GPU.
    void *d_x = nullptr, *d_pos = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_spec = nullptr;
    std::vector<void*> cstates(5, nullptr);
    auto cleanup = [&]() {
        if (d_x) (void)hipFree(d_x);
        if (d_pos) (void)hipFree(d_pos);
        if (d_cos) (void)hipFree(d_cos);
        if (d_sin) (void)hipFree(d_sin);
        if (d_spec) (void)hipFree(d_spec);
        for (void* p : cstates) if (p) (void)hipFree(p);
    };
    const size_t x_bytes = static_cast<size_t>(T) * H * sizeof(uint16_t);
    const size_t spec_bytes = static_cast<size_t>(T) * spec_dim * sizeof(uint16_t);
    if (hipMalloc(&d_x, x_bytes) != hipSuccess ||
        hipMalloc(&d_pos, static_cast<size_t>(T) * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_cos, static_cast<size_t>(T) * (D / 2) * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&d_sin, static_cast<size_t>(T) * (D / 2) * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&d_spec, spec_bytes) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::OutOfMemory, "failed allocating codec decoder buffers");
    }
    for (void*& p : cstates) {
        if (hipMalloc(&p, 6u * H * sizeof(uint16_t)) != hipSuccess ||
            hipMemset(p, 0, 6u * H * sizeof(uint16_t)) != hipSuccess) {
            cleanup();
            return Status::error(StatusCode::OutOfMemory, "failed allocating codec conv states");
        }
    }
    std::vector<int32_t> pos(static_cast<size_t>(T));
    for (int i = 0; i < T; ++i) pos[static_cast<size_t>(i)] = i;
    std::vector<uint16_t> hcos, hsin;
    build_rope_1d_bf16(T, D, cfg_.codec_rope_theta, hcos, hsin);
    if (hipMemcpy(d_x, h_in.data(), x_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_pos, pos.data(), pos.size() * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_cos, hcos.data(), hcos.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_sin, hsin.data(), hsin.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "codec decoder H2D failed");
    }

    Graph cg;
    std::vector<std::pair<uint32_t, void*>> cbinds;
    if (Status st = build_codec_decoder_graph(*opset_, cfg_, *aloom_, T, d_x, d_pos, d_cos, d_sin, cstates, cg, cbinds); !st) {
        cleanup();
        return st;
    }
    CompileOptions co; co.device = DeviceType::Hip; co.target_arch = target_arch_; co.enable_hip_graph = false;
    Executable cex;
    if (Status st = Executable::compile(cg, *opset_, *kernels_, co, cex); !st) { cleanup(); return st; }
    Bindings cb(cex);
    for (const auto& bp : cbinds) {
        if (Status st = cb.set_input(bp.first, bp.second); !st) { cleanup(); return st; }
    }
    if (Status st = cb.set_output(0u, d_spec); !st) { cleanup(); return st; }
    if (Status st = cex.run(cb, static_cast<hipStream_t>(stream_)); !st) { cleanup(); return st; }
    std::vector<uint16_t> h_spec(static_cast<size_t>(T) * spec_dim);
    if (hipStreamSynchronize(static_cast<hipStream_t>(stream_)) != hipSuccess ||
        hipMemcpy(h_spec.data(), d_spec, spec_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "codec decoder D2H failed");
    }
    cleanup();

    // 3. Inverse real DFT (n_fft=1280, hop=320) + overlap-add with squared Hann envelope.
    const int n_fft = static_cast<int>(cfg_.codec_n_fft);
    const int hop = static_cast<int>(cfg_.codec_hop_length);
    const int win = static_cast<int>(cfg_.codec_win_length);
    const int n_freqs = n_fft / 2 + 1;  // 641
    const size_t out_len = static_cast<size_t>(T - 1) * hop + win;
    out_pcm.assign(out_len, 0.0f);
    std::vector<float> env(out_len, 0.0f);

    // Precompute cos/sin table [n_fft, n_freqs].
    std::vector<float> re(static_cast<size_t>(n_freqs)), im(static_cast<size_t>(n_freqs));
    std::vector<float> cos_t(static_cast<size_t>(n_freqs) * n_fft);
    std::vector<float> sin_t(static_cast<size_t>(n_freqs) * n_fft);
    for (int k = 0; k < n_freqs; ++k) {
        const double w = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(n_fft);
        for (int n = 0; n < n_fft; ++n) {
            cos_t[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::cos(w * n));
            sin_t[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::sin(w * n));
        }
    }
    const float inv_n = 1.0f / static_cast<float>(n_fft);
    for (int t = 0; t < T; ++t) {
        const uint16_t* row = h_spec.data() + static_cast<size_t>(t) * spec_dim;
        for (int k = 0; k < n_freqs; ++k) {
            const float mag = std::exp(bf16_to_f32(row[k]));
            const float ang = bf16_to_f32(row[n_freqs + k]);
            re[static_cast<size_t>(k)] = mag * std::cos(ang);
            im[static_cast<size_t>(k)] = mag * std::sin(ang);
        }
        const size_t base = static_cast<size_t>(t) * hop;
        for (int n = 0; n < win; ++n) {
            float s = re[0];
            for (int k = 1; k < n_freqs - 1; ++k) {
                const float c = cos_t[static_cast<size_t>(k) * n_fft + n];
                const float sn = sin_t[static_cast<size_t>(k) * n_fft + n];
                s += 2.0f * (re[static_cast<size_t>(k)] * c - im[static_cast<size_t>(k)] * sn);
            }
            s += re[static_cast<size_t>(n_freqs - 1)] * cos_t[static_cast<size_t>(n_freqs - 1) * n_fft + n];
            const float wv = istft_win_[static_cast<size_t>(n)];
            out_pcm[base + n] += (s * inv_n) * wv;
            env[base + n] += wv * wv;
        }
    }
    for (size_t i = 0; i < out_len; ++i) {
        if (env[i] > 1e-8f) out_pcm[i] /= env[i];
    }
    return Status::ok();
#endif
}

Status Lfm3AudioOutputRunner::decode_codes_to_wav(
    const int32_t* codes,
    int num_frames,
    std::vector<uint8_t>& out_wav) {
    std::vector<float> pcm;
    if (Status st = decode_codes_to_pcm(codes, num_frames, pcm); !st) return st;
    out_wav = encode_wav_pcm16(pcm.data(), pcm.size(), static_cast<int>(cfg_.codec_sample_rate));
    return Status::ok();
}

} // namespace loom
