#include "loom/graph.hpp"
#include "loom/kv_cache.hpp"
#include "loom/loom_container.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/weight_store.hpp"
#include "register_kernels_gfx1201.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace loom;

namespace {

int select_gfx1201_device() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
            std::string arch(prop.gcnArchName);
            if (arch.rfind("gfx1201", 0) == 0) {
                std::fprintf(stderr, "[loom_run] device %d: %s (%s)\n", i, prop.name, prop.gcnArchName);
                return i;
            }
        }
    }
    return 0;
}

bool hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "[loom_run] HIP error in %s: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::strtol(tok.c_str(), nullptr, 10)));
    }
    return out;
}

bool is_eos(int32_t id, const std::vector<int32_t>& eos_ids) {
    return std::find(eos_ids.begin(), eos_ids.end(), id) != eos_ids.end();
}

void build_rope_tables_bf16(uint32_t max_seq, uint32_t head_dim, double theta,
                            std::vector<uint16_t>& cos_out, std::vector<uint16_t>& sin_out) {
    const uint32_t half_d = head_dim / 2u;
    cos_out.resize(static_cast<size_t>(max_seq) * half_d);
    sin_out.resize(static_cast<size_t>(max_seq) * half_d);
    std::vector<double> inv_freq(half_d);
    for (uint32_t i = 0; i < half_d; ++i) {
        const double exp_v = static_cast<double>(2u * i) / static_cast<double>(head_dim);
        inv_freq[i] = 1.0 / std::pow(theta, exp_v);
    }
    for (uint32_t p = 0; p < max_seq; ++p) {
        const size_t base = static_cast<size_t>(p) * half_d;
        for (uint32_t i = 0; i < half_d; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[i];
            cos_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::cos(ang)));
            sin_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::sin(ang)));
        }
    }
}

struct InputBind {
    uint32_t idx = 0;
    void* ptr = nullptr;
};

Status build_llama_graph(const OpsetRegistry& opset,
                          const ModelConfig& cfg,
                          const WeightStore& weights,
                          const LoomContainer* loom_c,
                          int32_t act_group_override,
                          KvCache& kv,
                          uint32_t max_seq,
                          uint32_t M,
                          bool emit_lm_head,
                          void* d_tok_ids,
                          void* d_cos,
                          void* d_sin,
                          Graph& out_graph,
                          std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& wname, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        return bind_in(wname, wt->desc, wt->device_ptr, tid);
    };
    AttrMap lin_attrs;
    lin_attrs.set("trans_b", true);
    auto emit_linear = [&](uint32_t x_tid, const std::string& wname, uint32_t w_tid, uint32_t& out_tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        std::vector<uint32_t> o;
        if (wt->desc.dtype == DType::INT4_SYM_G) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "INT4 weight requires .loom QMET metadata: " + wname);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT4 weight: " + wname);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            const int64_t wg = static_cast<int64_t>(qe->group_size);
            const int64_t k_dim = wt->desc.dims[1];
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            int64_t ag = act_group_override;
            if (ag < 0) {
                if (rb == 128 && wg == k_dim) ag = 0;     // 4 bpw pc + RWHT-128: pure i32 inner loop!
                else if (rb == 128) ag = 128;             // g32 + RWHT-128: best KL (0.167)!
                else ag = 32;                             // unrotated g32: 6.7x lower act error!
            }
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("group_size", wg);
            qa.set("act_group_size", ag);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i4_w4a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, o); !st) return st;
            out_tid = o[0];
            return Status::ok();
        }
        if (Status st = gb.add_node("core", "linear", {x_tid, w_tid}, 1, lin_attrs, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };

    const DType dt = cfg.dtype;
    const int64_t Mi = static_cast<int64_t>(M);
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    const int64_t HQ = static_cast<int64_t>(cfg.num_attention_heads);
    const int64_t HKV = static_cast<int64_t>(cfg.num_key_value_heads);
    const int64_t D = static_cast<int64_t>(cfg.head_dim);
    const int64_t half_d = D / 2;

    uint32_t tok_id = 0, pos_ids = 0, seq_len = 0, cos_t = 0, sin_t = 0;
    if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok_ids, tok_id); !st) return st;
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), kv.pos_ids_ptr(), pos_ids); !st) return st;
    if (Status st = bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), kv.seq_len_ptr(), seq_len); !st) return st;
    if (Status st = bind_in("cos", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), half_d}), d_cos, cos_t); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), half_d}), d_sin, sin_t); !st) return st;

    uint32_t w_emb = 0;
    if (Status st = bind_w("model.embed_tokens.weight", w_emb); !st) return st;

    std::vector<uint32_t> tmp;
    if (Status st = gb.add_node("core", "embedding", {w_emb, tok_id}, 1, AttrMap{}, {}, tmp); !st) return st;
    uint32_t h = tmp[0];

    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", static_cast<int64_t>(D));
    rope_attrs.set("interleaved", false);
    AttrMap sdpa_attrs;
    sdpa_attrs.set("causal", true);
    sdpa_attrs.set("scale", 0.0);
    AttrMap r_q_attrs;
    r_q_attrs.set("shape", std::vector<int64_t>{Mi, HQ, D});
    AttrMap r_kv_attrs;
    r_kv_attrs.set("shape", std::vector<int64_t>{Mi, HKV, D});
    AttrMap r_flat_attrs;
    r_flat_attrs.set("shape", std::vector<int64_t>{Mi, H});

    const TensorDesc kv_desc = kv.kv_desc();

    struct I4Meta {
        const WeightTensor* wt = nullptr;
        const LoomQuantEntry* qe = nullptr;
        int64_t wg = 0;
        int64_t ag = 0;
        int64_t rb = 0;
        int64_t seed = 1337;
    };
    auto get_i4_meta = [&](const std::string& wname, I4Meta& m) -> bool {
        m.wt = weights.find(wname);
        if (!m.wt || m.wt->desc.dtype != DType::INT4_SYM_G || !loom_c) return false;
        m.qe = loom_c->find_quant_for_tensor(wname);
        if (!m.qe || m.qe->scale_tensor.empty()) return false;
        m.wg = static_cast<int64_t>(m.qe->group_size);
        const int64_t k_dim = m.wt->desc.dims[1];
        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
        m.ag = act_group_override;
        if (m.ag < 0) {
            if (m.rb == 128 && m.wg == k_dim) m.ag = 0;
            else if (m.rb == 128) m.ag = 128;
            else m.ag = 32;
        }
        m.seed = static_cast<int64_t>(m.qe->rot_seed);
        return true;
    };
    auto same_i4_cfg = [](const I4Meta& a, const I4Meta& b) -> bool {
        return a.wg == b.wg && a.ag == b.ag && a.rb == b.rb && a.seed == b.seed &&
               a.wt->desc.dims[1] == b.wt->desc.dims[1];
    };

    bool has_pending_res = false;
    uint32_t pending_res = 0;

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t w_n1 = 0, w_q = 0, w_k = 0, w_v = 0, w_o = 0;
        uint32_t w_n2 = 0, w_g = 0, w_u = 0, w_d = 0;
        uint32_t kc = 0, vc = 0;
        const std::string qn = p + "self_attn.q_proj.weight";
        const std::string kn = p + "self_attn.k_proj.weight";
        const std::string vn = p + "self_attn.v_proj.weight";
        const std::string on = p + "self_attn.o_proj.weight";
        const std::string gn = p + "mlp.gate_proj.weight";
        const std::string un = p + "mlp.up_proj.weight";
        const std::string dn = p + "mlp.down_proj.weight";
        if (Status st = bind_w(p + "input_layernorm.weight", w_n1); !st) return st;
        if (Status st = bind_w(qn, w_q); !st) return st;
        if (Status st = bind_w(kn, w_k); !st) return st;
        if (Status st = bind_w(vn, w_v); !st) return st;
        if (Status st = bind_w(on, w_o); !st) return st;
        if (Status st = bind_w(p + "post_attention_layernorm.weight", w_n2); !st) return st;
        if (Status st = bind_w(gn, w_g); !st) return st;
        if (Status st = bind_w(un, w_u); !st) return st;
        if (Status st = bind_w(dn, w_d); !st) return st;
        if (Status st = bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, kv.layer_k(l), kc); !st) return st;
        if (Status st = bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, kv.layer_v(l), vc); !st) return st;
        uint32_t ks = 0, vs = 0;
        if (kv.is_int8()) {
            const TensorDesc kvs_desc = kv.kv_scale_desc();
            if (Status st = bind_in("l" + std::to_string(l) + ".k_scale", kvs_desc, kv.layer_k_scale(l), ks); !st) return st;
            if (Status st = bind_in("l" + std::to_string(l) + ".v_scale", kvs_desc, kv.layer_v_scale(l), vs); !st) return st;
        }

        uint32_t q_lin = 0, k_lin = 0, v_lin = 0;
        I4Meta mq, mk, mv;
        if (get_i4_meta(qn, mq) && get_i4_meta(kn, mk) && get_i4_meta(vn, mv) &&
            same_i4_cfg(mq, mk) && same_i4_cfg(mq, mv) && (mq.wt->desc.dims[1] % 128) == 0) {
            uint32_t wsq = 0, wsk = 0, wsv = 0;
            if (Status st = bind_w(mq.qe->scale_tensor, wsq); !st) return st;
            if (Status st = bind_w(mk.qe->scale_tensor, wsk); !st) return st;
            if (Status st = bind_w(mv.qe->scale_tensor, wsv); !st) return st;
            AttrMap rq_attrs;
            rq_attrs.set("eps", cfg.rms_norm_eps);
            rq_attrs.set("group_size", mq.wg);
            rq_attrs.set("act_group_size", mq.ag);
            rq_attrs.set("rot_block", mq.rb);
            rq_attrs.set("rot_seed", mq.seed);
            uint32_t xq = 0, xs = 0, xsum = 0;
            if (has_pending_res) {
                std::vector<uint32_t> q4o;
                if (Status st = gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {h, pending_res, w_n1}, 4, rq_attrs, {}, q4o); !st) return st;
                h = q4o[0]; xq = q4o[1]; xs = q4o[2]; xsum = q4o[3];
                has_pending_res = false;
            } else {
                std::vector<uint32_t> q3o;
                if (Status st = gb.add_node("core", "rmsnorm_rwht_quant_a8", {h, w_n1}, 3, rq_attrs, {}, q3o); !st) return st;
                xq = q3o[0]; xs = q3o[1]; xsum = q3o[2];
            }
            AttrMap pa;
            pa.set("group_size", mq.wg);
            pa.set("act_group_size", mq.ag);
            if (M == 1u) {
                std::vector<uint32_t> qkvo;
                if (Status st = gb.add_node("core", "linear_i4_w4a8_qkv", {xq, xs, xsum, w_q, wsq, w_k, wsk, w_v, wsv}, 3, pa, {}, qkvo); !st) return st;
                q_lin = qkvo[0];
                k_lin = qkvo[1];
                v_lin = qkvo[2];
            } else {
                pa.set("trans_b", true);
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_q, wsq}, 1, pa, {}, tmp); !st) return st;
                q_lin = tmp[0];
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_k, wsk}, 1, pa, {}, tmp); !st) return st;
                k_lin = tmp[0];
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_v, wsv}, 1, pa, {}, tmp); !st) return st;
                v_lin = tmp[0];
            }
        } else {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            if (Status st = gb.add_node("core", "rmsnorm", {h, w_n1}, 1, norm_attrs, {}, tmp); !st) return st;
            const uint32_t n1 = tmp[0];
            if (Status st = emit_linear(n1, qn, w_q, q_lin); !st) return st;
            if (Status st = emit_linear(n1, kn, w_k, k_lin); !st) return st;
            if (Status st = emit_linear(n1, vn, w_v, v_lin); !st) return st;
        }

        if (Status st = gb.add_node("core", "reshape", {q_lin}, 1, r_q_attrs, {}, tmp); !st) return st;
        const uint32_t q3 = tmp[0];
        if (Status st = gb.add_node("core", "reshape", {k_lin}, 1, r_kv_attrs, {}, tmp); !st) return st;
        const uint32_t k3 = tmp[0];
        if (Status st = gb.add_node("core", "reshape", {v_lin}, 1, r_kv_attrs, {}, tmp); !st) return st;
        const uint32_t v3 = tmp[0];

        std::vector<uint32_t> q_rot;
        if (kv.is_int8()) {
            if (Status st = gb.add_node("core", "rope_kv_append_i8", {q3, k3, v3, cos_t, sin_t, pos_ids, kc, vc, ks, vs}, 1, rope_attrs, {}, q_rot); !st) return st;
            if (Status st = gb.add_node("core", "sdpa_kv_i8", {q_rot[0], kc, vc, ks, vs, seq_len}, 1, sdpa_attrs, {}, tmp); !st) return st;
        } else {
            if (Status st = gb.add_node("core", "rope_kv_append", {q3, k3, v3, cos_t, sin_t, pos_ids, kc, vc}, 1, rope_attrs, {}, q_rot); !st) return st;
            if (Status st = gb.add_node("core", "sdpa", {q_rot[0], kc, vc, seq_len}, 1, sdpa_attrs, {}, tmp); !st) return st;
        }
        if (Status st = gb.add_node("core", "reshape", {tmp[0]}, 1, r_flat_attrs, {}, tmp); !st) return st;
        uint32_t o_lin = 0;
        if (Status st = emit_linear(tmp[0], on, w_o, o_lin); !st) return st;
        pending_res = o_lin;
        has_pending_res = true;

        I4Meta mg, mu, md;
        const bool can_gu = get_i4_meta(gn, mg) && get_i4_meta(un, mu) && same_i4_cfg(mg, mu) &&
                            (mg.wt->desc.dims[1] % 128) == 0;
        uint32_t down = 0;
        if (can_gu) {
            uint32_t wsg = 0, wsu = 0;
            if (Status st = bind_w(mg.qe->scale_tensor, wsg); !st) return st;
            if (Status st = bind_w(mu.qe->scale_tensor, wsu); !st) return st;
            AttrMap rq_attrs;
            rq_attrs.set("eps", cfg.rms_norm_eps);
            rq_attrs.set("group_size", mg.wg);
            rq_attrs.set("act_group_size", mg.ag);
            rq_attrs.set("rot_block", mg.rb);
            rq_attrs.set("rot_seed", mg.seed);
            std::vector<uint32_t> q4o;
            if (Status st = gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {h, pending_res, w_n2}, 4, rq_attrs, {}, q4o); !st) return st;
            h = q4o[0];
            has_pending_res = false;
            const uint32_t xq = q4o[1], xs = q4o[2], xsum = q4o[3];

            const bool has_d = get_i4_meta(dn, md);
            const int64_t gn_dim = mg.wt->desc.dims[0];
            const int64_t gk_dim = mg.wt->desc.dims[1];
            const bool can_gu_q8 =
                (M == 1u) && has_d &&
                ((mg.wg == 32 && mg.ag == 128 && md.wg == 32 && md.ag == 128 && md.rb == 128 && (gn_dim % 128) == 0) ||
                 (mg.wg == 32 && mg.ag == 32 && md.wg == 32 && md.ag == 32 && md.rb == 0 && (gn_dim % 32) == 0) ||
                 (mg.wg == gk_dim && mg.ag == 128 && md.wg == gn_dim && md.ag == 128 && md.rb == 128 && (gn_dim % 128) == 0));
            if (can_gu_q8) {
                uint32_t wsd = 0;
                if (Status st = bind_w(md.qe->scale_tensor, wsd); !st) return st;
                AttrMap guqa;
                guqa.set("group_size", mg.wg);
                guqa.set("act_group_size", mg.ag);
                guqa.set("out_group_size", md.wg);
                guqa.set("out_act_group_size", md.ag);
                guqa.set("out_rot_block", md.rb);
                guqa.set("out_rot_seed", md.seed);
                std::vector<uint32_t> ox3;
                if (Status st = gb.add_node("core", "linear_i4_w4a8_gu_silu_q8", {xq, xs, xsum, w_g, wsg, w_u, wsu}, 3, guqa, {}, ox3); !st) return st;
                AttrMap da;
                da.set("group_size", md.wg);
                da.set("act_group_size", md.ag);
                da.set("trans_b", true);
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {ox3[0], ox3[1], ox3[2], w_d, wsd}, 1, da, {}, tmp); !st) return st;
                down = tmp[0];
            } else {
                AttrMap pa;
                pa.set("group_size", mg.wg);
                pa.set("act_group_size", mg.ag);
                uint32_t mlp_mid = 0;
                if (M == 1u) {
                    if (Status st = gb.add_node("core", "linear_i4_w4a8_gu_silu", {xq, xs, xsum, w_g, wsg, w_u, wsu}, 1, pa, {}, tmp); !st) return st;
                    mlp_mid = tmp[0];
                } else {
                    pa.set("trans_b", true);
                    if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_g, wsg}, 1, pa, {}, tmp); !st) return st;
                    const uint32_t gate = tmp[0];
                    if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_u, wsu}, 1, pa, {}, tmp); !st) return st;
                    const uint32_t up = tmp[0];
                    if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, tmp); !st) return st;
                    mlp_mid = tmp[0];
                }
                if (Status st = emit_linear(mlp_mid, dn, w_d, down); !st) return st;
            }
        } else {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            if (Status st = gb.add_node("core", "rmsnorm", {h, w_n2}, 1, norm_attrs, {}, tmp); !st) return st;
            const uint32_t n2 = tmp[0];
            uint32_t gate = 0, up = 0;
            if (Status st = emit_linear(n2, gn, w_g, gate); !st) return st;
            if (Status st = emit_linear(n2, un, w_u, up); !st) return st;
            if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, tmp); !st) return st;
            if (Status st = emit_linear(tmp[0], dn, w_d, down); !st) return st;
        }
        pending_res = down;
        has_pending_res = true;
    }

    if (has_pending_res) {
        if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
        h = tmp[0];
    }

    if (!emit_lm_head) {
        if (Status st = gb.mark_output(h, "hidden"); !st) return st;
        return gb.finalize(out_graph);
    }

    const std::string lm_name = cfg.tie_word_embeddings ? "model.embed_tokens.weight" : "lm_head.weight";
    uint32_t w_fn = 0, w_lm = 0;
    if (Status st = bind_w("model.norm.weight", w_fn); !st) return st;
    if (cfg.tie_word_embeddings) {
        w_lm = w_emb;
    } else {
        if (Status st = bind_w(lm_name, w_lm); !st) return st;
    }

    if (Status st = gb.add_node("core", "rmsnorm", {h, w_fn}, 1, norm_attrs, {}, tmp); !st) return st;
    uint32_t logits_tid = 0;
    if (Status st = emit_linear(tmp[0], lm_name, w_lm, logits_tid); !st) return st;
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_lm_head_graph(const OpsetRegistry& opset,
                           const ModelConfig& cfg,
                           const WeightStore& weights,
                           const LoomContainer* loom_c,
                           int32_t act_group_override,
                           void* d_h_last,
                           Graph& out_graph,
                           std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    const std::string lm_name = cfg.tie_word_embeddings ? "model.embed_tokens.weight" : "lm_head.weight";
    const WeightTensor* w_fn = weights.find("model.norm.weight");
    const WeightTensor* w_lm = weights.find(lm_name);
    if (!w_fn || !w_lm) return Status::error(StatusCode::NotFound, "missing norm/lm_head weight");
    uint32_t h = 0, n = 0, lm = 0;
    if (Status st = bind_in("h_last", TensorDesc::make_dense(cfg.dtype, {1, static_cast<int64_t>(cfg.hidden_size)}), d_h_last, h); !st) return st;
    if (Status st = bind_in("model.norm.weight", w_fn->desc, w_fn->device_ptr, n); !st) return st;
    if (Status st = bind_in("lm_head.weight", w_lm->desc, w_lm->device_ptr, lm); !st) return st;
    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    std::vector<uint32_t> tmp;
    if (Status st = gb.add_node("core", "rmsnorm", {h, n}, 1, norm_attrs, {}, tmp); !st) return st;
    uint32_t logits_tid = 0;
    if (w_lm->desc.dtype == DType::INT4_SYM_G && loom_c) {
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(lm_name);
        if (!qe) return Status::error(StatusCode::VerifyFailed, "missing QMET for lm_head");
        const WeightTensor* ws = weights.find(qe->scale_tensor);
        if (!ws) return Status::error(StatusCode::NotFound, "missing lm_head scale tensor");
        uint32_t ws_tid = 0;
        if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
        const int64_t wg = static_cast<int64_t>(qe->group_size);
        const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        int64_t ag = act_group_override;
        if (ag < 0) ag = (rb == 128 && wg == w_lm->desc.dims[1]) ? 0 : (rb == 128 ? 128 : 32);
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("group_size", wg);
        qa.set("act_group_size", ag);
        qa.set("rot_block", rb);
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i4_w4a8", {tmp[0], lm, ws_tid}, 1, qa, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    } else {
        AttrMap lin_attrs;
        lin_attrs.set("trans_b", true);
        if (Status st = gb.add_node("core", "linear", {tmp[0], lm}, 1, lin_attrs, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    }
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    return gb.finalize(out_graph);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir = "MiniCPM5-Raw";
    std::string vision_path;
    std::string kv_dtype_str = "bf16";
    std::string prompt_csv = "0";
    std::string dump_logits_path;
    int max_new = 32;
    int32_t act_group = -1; // -1 = auto from QMET (rot+g32->128, rot+pc->0, unrot->32)
    uint32_t max_seq = 4096;
    uint32_t chunk_size = 128;
    bool ignore_eos = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
        else if (a == "--kv-dtype" && i + 1 < argc) kv_dtype_str = argv[++i];
        else if (a == "--act-group" && i + 1 < argc) act_group = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
        else if (a == "--max-new" && i + 1 < argc) max_new = std::max(1, static_cast<int>(std::strtol(argv[++i], nullptr, 10)));
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::max<uint32_t>(64, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        else if (a == "--chunk-size" && i + 1 < argc) chunk_size = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--ignore-eos") ignore_eos = true;
    }

    const std::vector<int32_t> prompt_ids = parse_csv_ids(prompt_csv);
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "[loom_run] empty --prompt-ids\n");
        return 1;
    }
    if (prompt_ids.size() + static_cast<size_t>(max_new) > max_seq) {
        std::fprintf(stderr, "[loom_run] prompt + max_new exceeds --max-seq (%u)\n", max_seq);
        return 1;
    }

    const int dev = select_gfx1201_device();
    if (dev < 0 || !hip_ok(hipSetDevice(dev), "hipSetDevice")) return 1;

    ModelConfig cfg;
    const auto t_load0 = std::chrono::steady_clock::now();
    std::unique_ptr<SafetensorsLoader> st_weights;
    std::unique_ptr<LoomContainer> loom_weights;
    const WeightStore* weights_ptr = nullptr;

    if (std::filesystem::is_regular_file(model_dir)) {
        loom_weights = std::make_unique<LoomContainer>();
        if (Status st = LoomContainer::open_and_load_file(model_dir, *loom_weights); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return 1;
        }
        if (Status st = loom_weights->to_model_config(cfg); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return 1;
        }
        weights_ptr = loom_weights.get();
        if (!vision_path.empty()) {
            LoomContainer vloom;
            if (Status st = LoomContainer::open_file(vision_path, vloom); !st) {
                std::fprintf(stderr, "[loom_run] vision open failed: %s\n", st.message.c_str());
                return 1;
            }
            if (Status st = vloom.validate_companion(*loom_weights); !st) {
                std::fprintf(stderr, "[loom_run] vision companion invalid: %s\n", st.message.c_str());
                return 1;
            }
            std::fprintf(stderr, "[loom_run] verified .vloom companion: %s (vision_tower=%d, role=%s, tensors=%zu)\n",
                         vision_path.c_str(), vloom.is_vision_tower() ? 1 : 0, vloom.role().c_str(), vloom.tensor_count());
        }
    } else {
        if (Status st = ModelConfig::load_json(model_dir + "/config.json", cfg); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return 1;
        }
        st_weights = std::make_unique<SafetensorsLoader>();
        if (Status st = SafetensorsLoader::load_dir(model_dir, *st_weights); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return 1;
        }
        weights_ptr = st_weights.get();
    }
    if (cfg.dtype != DType::BF16) {
        std::fprintf(stderr, "[loom_run] M5 runner currently expects BF16 weights\n");
        return 1;
    }
    const WeightStore& weights = *weights_ptr;
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::fprintf(stderr, "[loom_run] loaded %zu tensors (%.2f GB) in %.1f ms%s\n",
                 weights.tensor_count(), static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                 load_ms, loom_weights ? " [loom]" : " [safetensors]");

    KvCacheConfig kv_cfg;
    kv_cfg.num_layers = cfg.num_hidden_layers;
    kv_cfg.max_seq_len = max_seq;
    kv_cfg.num_kv_heads = cfg.num_key_value_heads;
    kv_cfg.head_dim = cfg.head_dim;
    if (kv_dtype_str == "int8" || kv_dtype_str == "i8") {
        kv_cfg.dtype = DType::INT8;
    } else if (kv_dtype_str == "bf16") {
        kv_cfg.dtype = cfg.dtype;
    } else {
        std::fprintf(stderr, "[loom_run] unsupported --kv-dtype '%s' (use bf16 or int8)\n", kv_dtype_str.c_str());
        return 1;
    }
    kv_cfg.max_batch_tokens = std::max<uint32_t>(16u, chunk_size);
    KvCache kv;
    if (Status st = KvCache::create(kv_cfg, kv); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return 1;
    }

    std::vector<uint16_t> h_cos, h_sin;
    build_rope_tables_bf16(max_seq, cfg.head_dim, cfg.rope_theta, h_cos, h_sin);
    const size_t cs_bytes = h_cos.size() * sizeof(uint16_t);
    const size_t logits_bytes = static_cast<size_t>(cfg.vocab_size) * sizeof(uint16_t);
    const size_t h_row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t);
    const bool use_chunked = (chunk_size >= 16u && prompt_ids.size() >= static_cast<size_t>(chunk_size));

    void *d_tok = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_logits = nullptr;
    void *d_chunk_tok = nullptr, *d_h_chunk = nullptr, *d_h_last = nullptr;
    if (!hip_ok(hipMalloc(&d_tok, sizeof(int32_t)), "d_tok") ||
        !hip_ok(hipMalloc(&d_cos, cs_bytes), "d_cos") ||
        !hip_ok(hipMalloc(&d_sin, cs_bytes), "d_sin") ||
        !hip_ok(hipMalloc(&d_logits, logits_bytes), "d_logits") ||
        !hip_ok(hipMemcpy(d_cos, h_cos.data(), cs_bytes, hipMemcpyHostToDevice), "H2D cos") ||
        !hip_ok(hipMemcpy(d_sin, h_sin.data(), cs_bytes, hipMemcpyHostToDevice), "H2D sin")) {
        return 1;
    }
    if (use_chunked) {
        if (!hip_ok(hipMalloc(&d_chunk_tok, static_cast<size_t>(chunk_size) * sizeof(int32_t)), "d_chunk_tok") ||
            !hip_ok(hipMalloc(&d_h_chunk, static_cast<size_t>(chunk_size) * h_row_bytes), "d_h_chunk") ||
            !hip_ok(hipMalloc(&d_h_last, h_row_bytes), "d_h_last")) {
            return 1;
        }
    }

    OpsetRegistry opset;
    if (!register_core_opset_v1(opset) || !register_core_opset_v2(opset)) return 1;
    KernelRegistry kernels;
    if (Status st = register_flydsl_kernels_gfx1201(opset, kernels); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return 1;
    }
    kernels.init_modules();

    Graph g;
    std::vector<InputBind> binds;
    if (Status st = build_llama_graph(opset, cfg, weights, loom_weights.get(), act_group, kv, max_seq, 1u, true, d_tok, d_cos, d_sin, g, binds); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return 1;
    }

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    if (Status st = Executable::compile(g, opset, kernels, opts, exec); !st) {
        std::fprintf(stderr, "[loom_run] compile failed: %s\n", st.message.c_str());
        return 1;
    }
    std::fprintf(stderr, "[loom_run] decode graph: nodes=%zu arena=%.2f MB ws=%.2f MB kv=%.2f MB hip_graph=%d\n",
                 exec.node_count(),
                 static_cast<double>(exec.arena_bytes()) / (1024.0 * 1024.0),
                 static_cast<double>(exec.workspace_bytes()) / (1024.0 * 1024.0),
                 static_cast<double>(kv.memory_bytes()) / (1024.0 * 1024.0),
                 exec.hip_graph_eligible() ? 1 : 0);

    Bindings b(exec);
    for (const InputBind& ib : binds) {
        if (Status st = b.set_input(ib.idx, ib.ptr); !st) return 1;
    }
    if (Status st = b.set_output(0, d_logits); !st) return 1;

    hipStream_t stream = nullptr;
    if (!hip_ok(hipStreamCreate(&stream), "hipStreamCreate")) return 1;
    if (Status st = exec.capture(b, stream); !st) {
        std::fprintf(stderr, "[loom_run] capture failed: %s\n", st.message.c_str());
        return 1;
    }

    Executable pf_exec, lm_exec;
    std::unique_ptr<Bindings> pf_b, lm_b;
    if (use_chunked) {
        Graph pg, lg;
        std::vector<InputBind> pbinds, lbinds;
        if (Status st = build_llama_graph(opset, cfg, weights, loom_weights.get(), act_group, kv, max_seq, chunk_size, false, d_chunk_tok, d_cos, d_sin, pg, pbinds); !st) {
            std::fprintf(stderr, "[loom_run] prefill graph build: %s\n", st.message.c_str());
            return 1;
        }
        if (Status st = Executable::compile(pg, opset, kernels, opts, pf_exec); !st) {
            std::fprintf(stderr, "[loom_run] prefill compile failed: %s\n", st.message.c_str());
            return 1;
        }
        pf_b = std::make_unique<Bindings>(pf_exec);
        for (const InputBind& ib : pbinds) {
            if (Status st = pf_b->set_input(ib.idx, ib.ptr); !st) return 1;
        }
        if (Status st = pf_b->set_output(0, d_h_chunk); !st) return 1;
        if (Status st = pf_exec.capture(*pf_b, stream); !st) {
            std::fprintf(stderr, "[loom_run] prefill capture failed: %s\n", st.message.c_str());
            return 1;
        }
        if (Status st = build_lm_head_graph(opset, cfg, weights, loom_weights.get(), act_group, d_h_last, lg, lbinds); !st) return 1;
        if (Status st = Executable::compile(lg, opset, kernels, opts, lm_exec); !st) return 1;
        lm_b = std::make_unique<Bindings>(lm_exec);
        for (const InputBind& ib : lbinds) {
            if (Status st = lm_b->set_input(ib.idx, ib.ptr); !st) return 1;
        }
        if (Status st = lm_b->set_output(0, d_logits); !st) return 1;
        if (Status st = lm_exec.capture(*lm_b, stream); !st) return 1;
        std::fprintf(stderr, "[loom_run] prefill graph (M=%u): nodes=%zu arena=%.2f MB ws=%.2f MB\n",
                     chunk_size, pf_exec.node_count(),
                     static_cast<double>(pf_exec.arena_bytes()) / (1024.0 * 1024.0),
                     static_cast<double>(pf_exec.workspace_bytes()) / (1024.0 * 1024.0));
    }

    std::vector<uint16_t> h_logits(cfg.vocab_size);
    auto step_token = [&](int32_t tok, int32_t pos, bool fetch_logits) -> bool {
        if (!hip_ok(hipMemcpyAsync(d_tok, &tok, sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D tok")) return false;
        if (Status st = kv.prepare_step(pos, 1, 1, stream); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return false;
        }
        if (Status st = exec.run(b, stream); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return false;
        }
        if (fetch_logits) {
            if (!hip_ok(hipMemcpyAsync(h_logits.data(), d_logits, logits_bytes, hipMemcpyDeviceToHost, stream), "D2H logits")) return false;
            if (!hip_ok(hipStreamSynchronize(stream), "sync logits")) return false;
        }
        return true;
    };

    auto argmax_logits = [&]() -> int32_t {
        int32_t best = 0;
        float best_v = -1e38f;
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            const float v = bf16_to_f32(h_logits[i]);
            if (v > best_v) {
                best_v = v;
                best = static_cast<int32_t>(i);
            }
        }
        return best;
    };

    // Chunked prefill for full chunks of `chunk_size`, M=1 decode graph for remaining tail tokens.
    const auto t_pf0 = std::chrono::steady_clock::now();
    size_t pf_pos = 0;
    if (use_chunked) {
        while (pf_pos + static_cast<size_t>(chunk_size) <= prompt_ids.size()) {
            const size_t cbytes = static_cast<size_t>(chunk_size) * sizeof(int32_t);
            if (!hip_ok(hipMemcpyAsync(d_chunk_tok, prompt_ids.data() + pf_pos, cbytes, hipMemcpyHostToDevice, stream), "H2D chunk_tok")) return 1;
            if (Status st = kv.prepare_step(static_cast<int32_t>(pf_pos), static_cast<int32_t>(chunk_size), static_cast<int32_t>(chunk_size), stream); !st) {
                std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
                return 1;
            }
            if (Status st = pf_exec.run(*pf_b, stream); !st) {
                std::fprintf(stderr, "[loom_run] prefill run failed: %s\n", st.message.c_str());
                return 1;
            }
            pf_pos += static_cast<size_t>(chunk_size);
        }
        if (pf_pos == prompt_ids.size()) {
            uint8_t* last_row = static_cast<uint8_t*>(d_h_chunk) + static_cast<size_t>(chunk_size - 1u) * h_row_bytes;
            if (!hip_ok(hipMemcpyAsync(d_h_last, last_row, h_row_bytes, hipMemcpyDeviceToDevice, stream), "D2D h_last")) return 1;
            if (Status st = lm_exec.run(*lm_b, stream); !st) return 1;
            if (!hip_ok(hipMemcpyAsync(h_logits.data(), d_logits, logits_bytes, hipMemcpyDeviceToHost, stream), "D2H logits")) return 1;
            if (!hip_ok(hipStreamSynchronize(stream), "sync logits")) return 1;
        }
    }
    for (size_t i = pf_pos; i < prompt_ids.size(); ++i) {
        const bool last = (i + 1 == prompt_ids.size());
        if (!step_token(prompt_ids[i], static_cast<int32_t>(i), last)) return 1;
    }
    const auto t_pf1 = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(logits_bytes));
    }

    // Greedy decode loop.
    std::vector<int32_t> generated;
    int32_t next_tok = argmax_logits();
    generated.push_back(next_tok);
    int32_t pos = static_cast<int32_t>(prompt_ids.size());

    const auto t_dc0 = std::chrono::steady_clock::now();
    for (int step = 1; step < max_new; ++step) {
        if (!ignore_eos && is_eos(next_tok, cfg.eos_token_ids)) break;
        if (!step_token(next_tok, pos++, true)) return 1;
        next_tok = argmax_logits();
        generated.push_back(next_tok);
    }
    const auto t_dc1 = std::chrono::steady_clock::now();
    const double dc_ms = std::chrono::duration<double, std::milli>(t_dc1 - t_dc0).count();
    const int dc_n = std::max(0, static_cast<int>(generated.size()) - 1);

    std::printf("GENERATED_IDS:");
    for (size_t i = 0; i < generated.size(); ++i) {
        std::printf("%s%d", (i == 0 ? " " : ","), generated[i]);
    }
    std::printf("\n");
    std::fprintf(stderr,
                 "[loom_run] prefill=%zu tok (%.1f ms, %.1f tok/s) | decode=%d tok (%.1f ms, %.2f ms/tok, %.2f tok/s) | replays=%llu/%llu\n",
                 prompt_ids.size(), pf_ms, pf_ms > 0.0 ? (prompt_ids.size() * 1000.0 / pf_ms) : 0.0,
                 dc_n, dc_ms,
                 dc_n > 0 ? dc_ms / dc_n : 0.0,
                 dc_ms > 0.0 ? (dc_n * 1000.0 / dc_ms) : 0.0,
                 static_cast<unsigned long long>(pf_exec.hip_graph_replay_count()),
                 static_cast<unsigned long long>(exec.hip_graph_replay_count()));

    if (d_chunk_tok) (void)hipFree(d_chunk_tok);
    if (d_h_chunk) (void)hipFree(d_h_chunk);
    if (d_h_last) (void)hipFree(d_h_last);
    (void)hipFree(d_tok);
    (void)hipFree(d_cos);
    (void)hipFree(d_sin);
    (void)hipFree(d_logits);
    (void)hipStreamDestroy(stream);
    return 0;
}
