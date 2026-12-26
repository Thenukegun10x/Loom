#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace loom;

namespace {

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_round(float f) { return bf16_to_f32(f32_to_bf16_rn(f)); }

int select_gfx1201_device() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
            std::string arch(prop.gcnArchName);
            if (arch.rfind("gfx1201", 0) == 0) return i;
        }
    }
    return -1;
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; o.bytes = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (p) (void)hipFree(p);
            p = o.p;
            bytes = o.bytes;
            o.p = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    ~DevBuf() { if (p) (void)hipFree(p); }
    bool alloc(size_t n) {
        bytes = std::max<size_t>(n, 16);
        return hipMalloc(&p, bytes) == hipSuccess;
    }
    bool upload(const void* src, size_t n) {
        return p && hipMemcpy(p, src, n, hipMemcpyHostToDevice) == hipSuccess;
    }
};

template <class T>
DevBuf dev_from_vec(const std::vector<T>& v) {
    DevBuf b;
    CHECK(b.alloc(v.size() * sizeof(T)));
    CHECK(b.upload(v.data(), v.size() * sizeof(T)));
    return b;
}

struct DFlashWeights {
    int H = 0, R = 0, V = 0, B = 0;
    std::vector<float> w_sr, w_w1, w_h, w_f, rnn_bias; // fp32 slices [3R, K]
    std::vector<uint16_t> hidden_out, hidden_bias, markov_w1, lm_head;
};

// Replicates the vLLM/DFlash reference recurrence on CPU using the same BF16
// rounding boundaries as the GPU graph.
void reference_markov(const DFlashWeights& w,
                      const std::vector<uint16_t>& hidden,   // [B, H]
                      const std::vector<uint16_t>& base,     // [B, V]
                      const std::vector<uint16_t>& f_rnn,    // [H]
                      int32_t anchor,
                      std::vector<float>& logits_out,        // [B-1, V]
                      std::vector<int32_t>& tokens_out) {    // [B-1]
    const int H = w.H, R = w.R, V = w.V, B = w.B;
    std::vector<uint16_t> state(static_cast<size_t>(R), 0);
    int32_t prev = anchor;
    logits_out.assign(static_cast<size_t>(B - 1) * V, 0.0f);
    tokens_out.assign(static_cast<size_t>(B - 1), 0);
    auto bf = [](float x) { return bf16_round(x); };
    for (int step = 1; step < B; ++step) {
        const uint16_t* hid = hidden.data() + static_cast<size_t>(step) * H;
        const uint16_t* emb = w.markov_w1.data() + static_cast<size_t>(prev) * R;
        std::vector<float> raw(static_cast<size_t>(3 * R));
        for (int o = 0; o < 3 * R; ++o) {
            double acc = w.rnn_bias[static_cast<size_t>(o)];
            const float* wr = w.w_sr.data() + static_cast<size_t>(o) * R;
            for (int k = 0; k < R; ++k) acc += static_cast<double>(wr[k]) * bf16_to_f32(state[static_cast<size_t>(k)]);
            const float* ww = w.w_w1.data() + static_cast<size_t>(o) * R;
            for (int k = 0; k < R; ++k) acc += static_cast<double>(ww[k]) * bf16_to_f32(emb[k]);
            const float* wh = w.w_h.data() + static_cast<size_t>(o) * H;
            for (int k = 0; k < H; ++k) acc += static_cast<double>(wh[k]) * bf16_to_f32(hid[k]);
            const float* wf = w.w_f.data() + static_cast<size_t>(o) * H;
            for (int k = 0; k < H; ++k) acc += static_cast<double>(wf[k]) * bf16_to_f32(f_rnn[k]);
            raw[static_cast<size_t>(o)] = bf(static_cast<float>(acc));
        }
        std::vector<uint16_t> new_state(static_cast<size_t>(R));
        std::vector<uint16_t> latent(static_cast<size_t>(R));
        for (int i = 0; i < R; ++i) {
            const float gr = raw[static_cast<size_t>(i)];
            const float cr = raw[static_cast<size_t>(R + i)];
            const float lr = raw[static_cast<size_t>(2 * R + i)];
            const float gate = bf(1.0f / (1.0f + std::exp(-gr)));
            const float cand = bf(std::tanh(cr));
            latent[static_cast<size_t>(i)] = f32_to_bf16_rn(std::tanh(lr));
            const float omg = bf(1.0f - gate);
            const float gs = bf(gate * bf16_to_f32(state[static_cast<size_t>(i)]));
            const float oc = bf(omg * cand);
            new_state[static_cast<size_t>(i)] = f32_to_bf16_rn(bf(gs + oc));
        }
        state = std::move(new_state);
        std::vector<float> corr_h(static_cast<size_t>(H));
        for (int h = 0; h < H; ++h) {
            double acc = 0.0;
            const uint16_t* wh = w.hidden_out.data() + static_cast<size_t>(h) * R;
            for (int k = 0; k < R; ++k) acc += static_cast<double>(bf16_to_f32(wh[k])) * bf16_to_f32(latent[static_cast<size_t>(k)]);
            corr_h[static_cast<size_t>(h)] = bf(static_cast<float>(acc) + bf16_to_f32(w.hidden_bias[static_cast<size_t>(h)]));
        }
        std::vector<float> corr_logits(static_cast<size_t>(V));
        for (int v = 0; v < V; ++v) {
            double acc = 0.0;
            const uint16_t* wh = w.lm_head.data() + static_cast<size_t>(v) * H;
            for (int h = 0; h < H; ++h) acc += static_cast<double>(bf16_to_f32(wh[h])) * corr_h[static_cast<size_t>(h)];
            corr_logits[static_cast<size_t>(v)] = bf(static_cast<float>(acc));
        }
        int32_t best_id = 0;
        float best_val = -1e30f;
        for (int v = 0; v < V; ++v) {
            const float b = bf16_to_f32(base[static_cast<size_t>(step) * V + v]);
            const float s = bf(b + corr_logits[static_cast<size_t>(v)]);
            const float l = bf(30.0f * std::tanh(s / 30.0f));
            logits_out[static_cast<size_t>(step - 1) * V + v] = l;
            if (l > best_val) { best_val = l; best_id = v; }
        }
        tokens_out[static_cast<size_t>(step - 1)] = best_id;
        prev = best_id;
    }
}

void run_markov_chain_gpu(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int H = 256, R = 32, V = 512, B = 8;
    DFlashWeights w;
    w.H = H; w.R = R; w.V = V; w.B = B;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    auto fill_bf16 = [&](size_t n, std::vector<uint16_t>& dst, float scale = 1.0f) {
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rn(nd(rng) * scale);
    };
    auto fill_f32 = [&](size_t n, std::vector<float>& dst) {
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(f32_to_bf16_rn(nd(rng)));
    };
    // Keep Markov projections at BF16-valued weights widened to FP32.
    fill_f32(static_cast<size_t>(3 * R) * R, w.w_sr);
    fill_f32(static_cast<size_t>(3 * R) * R, w.w_w1);
    fill_f32(static_cast<size_t>(3 * R) * H, w.w_h);
    fill_f32(static_cast<size_t>(3 * R) * H, w.w_f);
    fill_f32(static_cast<size_t>(3 * R), w.rnn_bias);
    fill_bf16(static_cast<size_t>(H) * R, w.hidden_out);
    fill_bf16(static_cast<size_t>(H), w.hidden_bias);
    fill_bf16(static_cast<size_t>(V) * R, w.markov_w1);
    fill_bf16(static_cast<size_t>(V) * H, w.lm_head);

    std::vector<uint16_t> hidden(static_cast<size_t>(B) * H);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = f32_to_bf16_rn(nd(rng) * 0.7f);
    std::vector<uint16_t> base(static_cast<size_t>(B) * V);
    for (size_t i = 0; i < base.size(); ++i) base[i] = f32_to_bf16_rn(nd(rng) * 2.0f);
    std::vector<uint16_t> f_rnn(static_cast<size_t>(H));
    for (size_t i = 0; i < f_rnn.size(); ++i) f_rnn[i] = f32_to_bf16_rn(nd(rng) * 0.7f);
    const int32_t anchor = 7;

    std::vector<float> ref_logits;
    std::vector<int32_t> ref_tokens;
    reference_markov(w, hidden, base, f_rnn, anchor, ref_logits, ref_tokens);

    // Device buffers.
    DevBuf d_hidden_out = dev_from_vec(w.hidden_out);
    DevBuf d_hidden_bias = dev_from_vec(w.hidden_bias);
    DevBuf d_markov_w1 = dev_from_vec(w.markov_w1);
    DevBuf d_lm_head = dev_from_vec(w.lm_head);
    DevBuf d_hidden = dev_from_vec(hidden);
    DevBuf d_base = dev_from_vec(base);
    DevBuf d_f_rnn = dev_from_vec(f_rnn);
    std::vector<DevBuf> d_sr(3), d_w1(3), d_h(3), d_f(3), d_bias(3);
    for (int q = 0; q < 3; ++q) {
        std::vector<float> vsr(w.w_sr.begin() + q * R * R, w.w_sr.begin() + (q + 1) * R * R);
        std::vector<float> vw1(w.w_w1.begin() + q * R * R, w.w_w1.begin() + (q + 1) * R * R);
        std::vector<float> vh(w.w_h.begin() + q * R * H, w.w_h.begin() + (q + 1) * R * H);
        std::vector<float> vf(w.w_f.begin() + q * R * H, w.w_f.begin() + (q + 1) * R * H);
        std::vector<float> vb(w.rnn_bias.begin() + q * R, w.rnn_bias.begin() + (q + 1) * R);
        d_sr[static_cast<size_t>(q)] = dev_from_vec(vsr);
        d_w1[static_cast<size_t>(q)] = dev_from_vec(vw1);
        d_h[static_cast<size_t>(q)] = dev_from_vec(vh);
        d_f[static_cast<size_t>(q)] = dev_from_vec(vf);
        d_bias[static_cast<size_t>(q)] = dev_from_vec(vb);
    }
    std::vector<uint16_t> ones(static_cast<size_t>(R), f32_to_bf16_rn(1.0f));
    std::vector<uint16_t> zero_b(static_cast<size_t>(R), 0);
    std::vector<uint16_t> neg1_b(static_cast<size_t>(R), f32_to_bf16_rn(-1.0f));
    std::vector<uint16_t> pos1_b(static_cast<size_t>(R), f32_to_bf16_rn(1.0f));
    std::vector<uint16_t> state0(static_cast<size_t>(R), 0);
    DevBuf d_ones = dev_from_vec(ones);
    DevBuf d_zero_b = dev_from_vec(zero_b);
    DevBuf d_neg1_b = dev_from_vec(neg1_b);
    DevBuf d_pos1_b = dev_from_vec(pos1_b);
    DevBuf d_state0 = dev_from_vec(state0);
    std::vector<int32_t> anchor_h{anchor};
    DevBuf d_anchor = dev_from_vec(anchor_h);

    GraphBuilder gb(opset, "core", 2);
    uint32_t n_in = 0;
    std::vector<void*> bind_ptrs;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) {
        CHECK(gb.add_input(name, desc, tid).is_ok());
        bind_ptrs.push_back(ptr);
        ++n_in;
    };
    auto add = [&](const char* op, const std::vector<uint32_t>& ins, uint32_t nout,
                   const AttrMap& attrs, std::vector<uint32_t>& outs) {
        CHECK(gb.add_node("core", op, ins, nout, attrs, {}, outs).is_ok());
    };
    auto reshape = [&](uint32_t in, const std::vector<int64_t>& sh, uint32_t& out) {
        AttrMap a; a.set("shape", sh);
        std::vector<uint32_t> o;
        add("reshape", {in}, 1, a, o);
        out = o[0];
    };
    auto cast = [&](uint32_t in, const char* dst, uint32_t& out) {
        AttrMap a; a.set("dst_dtype", std::string(dst));
        std::vector<uint32_t> o;
        add("cast", {in}, 1, a, o);
        out = o[0];
    };
    auto linear = [&](uint32_t x, uint32_t w_tid, uint32_t& out) {
        AttrMap a; a.set("trans_b", true);
        std::vector<uint32_t> o;
        add("linear", {x, w_tid}, 1, a, o);
        out = o[0];
    };

    uint32_t t_f_rnn = 0, t_state0 = 0, t_anchor = 0;
    bind_in("f_rnn", TensorDesc::make_dense(DType::BF16, {1, H}), d_f_rnn.p, t_f_rnn);
    bind_in("state0", TensorDesc::make_dense(DType::BF16, {1, R}), d_state0.p, t_state0);
    bind_in("anchor_tok", TensorDesc::make_dense(DType::INT32, {1}), d_anchor.p, t_anchor);
    uint32_t t_hout = 0, t_hbias = 0, t_mw1 = 0, t_lm = 0;
    uint32_t t_ones = 0, t_neg1_b = 0, t_pos1_b = 0;
    bind_in("hidden_out", TensorDesc::make_dense(DType::BF16, {H, R}), d_hidden_out.p, t_hout);
    bind_in("hidden_bias", TensorDesc::make_dense(DType::BF16, {1, H}), d_hidden_bias.p, t_hbias);
    bind_in("markov_w1", TensorDesc::make_dense(DType::BF16, {V, R}), d_markov_w1.p, t_mw1);
    bind_in("lm_head", TensorDesc::make_dense(DType::BF16, {V, H}), d_lm_head.p, t_lm);
    bind_in("ones", TensorDesc::make_dense(DType::BF16, {1, R}), d_ones.p, t_ones);
    bind_in("neg1_b", TensorDesc::make_dense(DType::BF16, {R}), d_neg1_b.p, t_neg1_b);
    bind_in("pos1_b", TensorDesc::make_dense(DType::BF16, {R}), d_pos1_b.p, t_pos1_b);


    uint32_t prog[3][4] = {};
    uint32_t pbias[3] = {};
    for (int q = 0; q < 3; ++q) {
        bind_in("w_sr_" + std::to_string(q), TensorDesc::make_dense(DType::FP32, {R, R}),
                d_sr[static_cast<size_t>(q)].p, prog[q][0]);
        bind_in("w_w1_" + std::to_string(q), TensorDesc::make_dense(DType::FP32, {R, R}),
                d_w1[static_cast<size_t>(q)].p, prog[q][1]);
        bind_in("w_h_" + std::to_string(q), TensorDesc::make_dense(DType::FP32, {R, H}),
                d_h[static_cast<size_t>(q)].p, prog[q][2]);
        bind_in("w_f_" + std::to_string(q), TensorDesc::make_dense(DType::FP32, {R, H}),
                d_f[static_cast<size_t>(q)].p, prog[q][3]);
        bind_in("rnn_bias_" + std::to_string(q), TensorDesc::make_dense(DType::FP32, {1, R}),
                d_bias[static_cast<size_t>(q)].p, pbias[q]);
    }

    uint32_t hid_rows[B] = {}, base_rows[B] = {};
    for (int i = 1; i < B; ++i) {
        bind_in("hid_row_" + std::to_string(i), TensorDesc::make_dense(DType::BF16, {1, H}),
                static_cast<uint8_t*>(d_hidden.p) + static_cast<size_t>(i) * H * sizeof(uint16_t),
                hid_rows[i]);
        bind_in("base_row_" + std::to_string(i), TensorDesc::make_dense(DType::BF16, {1, V}),
                static_cast<uint8_t*>(d_base.p) + static_cast<size_t>(i) * V * sizeof(uint16_t),
                base_rows[i]);
    }

    uint32_t state_cur = t_state0;
    uint32_t prev_tok = t_anchor;
    std::vector<uint32_t> out_logits_tids, out_tok_tids;
    for (int step = 1; step < B; ++step) {
        std::vector<uint32_t> emb_out;
        add("embedding", {t_mw1, prev_tok}, 1, AttrMap{}, emb_out);
        uint32_t state_f = 0, prev_f = 0, hid_f = 0, f_rnn_f = 0;
        cast(state_cur, "fp32", state_f);
        cast(emb_out[0], "fp32", prev_f);
        cast(hid_rows[static_cast<size_t>(step)], "fp32", hid_f);
        cast(t_f_rnn, "fp32", f_rnn_f);
        uint32_t raw[3] = {};
        for (int q = 0; q < 3; ++q) {
            uint32_t ps = 0, pw = 0, ph = 0, pf = 0;
            linear(state_f, prog[q][0], ps);
            linear(prev_f, prog[q][1], pw);
            linear(hid_f, prog[q][2], ph);
            linear(f_rnn_f, prog[q][3], pf);
            std::vector<uint32_t> s1, s2, s3, s4;
            add("add", {ps, pw}, 1, AttrMap{}, s1);
            add("add", {s1[0], ph}, 1, AttrMap{}, s2);
            add("add", {s2[0], pf}, 1, AttrMap{}, s3);
            add("add", {s3[0], pbias[q]}, 1, AttrMap{}, s4);
            cast(s4[0], "bf16", raw[q]);
        }

        std::vector<uint32_t> gate_o;
        add("sigmoid_mul", {t_ones, raw[0]}, 1, AttrMap{}, gate_o);
        AttrMap tanh_a; tanh_a.set("cap", 1.0);
        std::vector<uint32_t> cand_o, latent_o;
        add("softcap", {raw[1]}, 1, tanh_a, cand_o);
        add("softcap", {raw[2]}, 1, tanh_a, latent_o);

        std::vector<uint32_t> omg_f;
        add("affine_scale", {gate_o[0], t_neg1_b, t_neg1_b}, 1, AttrMap{}, omg_f);
        uint32_t omg_b = 0;
        cast(omg_f[0], "bf16", omg_b);
        std::vector<uint32_t> gs, oc, st_new;
        add("mul", {gate_o[0], state_cur}, 1, AttrMap{}, gs);
        add("mul", {omg_b, cand_o[0]}, 1, AttrMap{}, oc);
        add("add", {gs[0], oc[0]}, 1, AttrMap{}, st_new);

        uint32_t corr_h = 0, corr_logits = 0;
        linear(latent_o[0], t_hout, corr_h);
        std::vector<uint32_t> corr_hb;
        add("add", {corr_h, t_hbias}, 1, AttrMap{}, corr_hb);
        linear(corr_hb[0], t_lm, corr_logits);

        std::vector<uint32_t> sum_l, logits;
        add("add", {base_rows[static_cast<size_t>(step)], corr_logits}, 1, AttrMap{}, sum_l);
        AttrMap logit_cap; logit_cap.set("cap", 30.0);
        add("softcap", {sum_l[0]}, 1, logit_cap, logits);
        std::vector<uint32_t> tok;
        add("argmax", {logits[0]}, 1, AttrMap{}, tok);

        out_logits_tids.push_back(logits[0]);
        out_tok_tids.push_back(tok[0]);
        state_cur = st_new[0];
        prev_tok = tok[0];
    }

    for (size_t i = 0; i < out_logits_tids.size(); ++i) {
        CHECK(gb.mark_output(out_logits_tids[i], "logits_" + std::to_string(i + 1)).is_ok());
    }
    for (size_t i = 0; i < out_tok_tids.size(); ++i) {
        CHECK(gb.mark_output(out_tok_tids[i], "tok_" + std::to_string(i + 1)).is_ok());
    }
    Graph graph;
    CHECK(gb.finalize(graph).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    Status st = Executable::compile(graph, opset, kernels, opts, exec);
    if (!st) {
        std::fprintf(stderr, "[dflash] compile failed: %s\n", st.message.c_str());
    }
    CHECK(st.is_ok());
    if (!st.is_ok()) return;

    std::vector<DevBuf> d_logits(out_logits_tids.size());
    std::vector<DevBuf> d_toks(out_tok_tids.size());
    Bindings bind(exec);
    for (size_t i = 0; i < bind_ptrs.size(); ++i) CHECK(bind.set_input(static_cast<uint32_t>(i), bind_ptrs[i]).is_ok());
    std::vector<void*> out_ptrs;
    for (size_t i = 0; i < out_logits_tids.size(); ++i) {
        CHECK(d_logits[i].alloc(static_cast<size_t>(V) * sizeof(uint16_t)));
        CHECK(bind.set_output(static_cast<uint32_t>(i), d_logits[i].p).is_ok());
        out_ptrs.push_back(d_logits[i].p);
    }
    for (size_t i = 0; i < out_tok_tids.size(); ++i) {
        CHECK(d_toks[i].alloc(sizeof(int32_t)));
        CHECK(bind.set_output(static_cast<uint32_t>(out_logits_tids.size() + i), d_toks[i].p).is_ok());
        out_ptrs.push_back(d_toks[i].p);
    }
    Status cst = exec.capture(bind, stream);
    if (!cst) std::fprintf(stderr, "[dflash] markov capture failed: %s\n", cst.message.c_str());
    CHECK(cst.is_ok());
    Status rstat = exec.run(bind, stream);
    if (!rstat) std::fprintf(stderr, "[dflash] markov run failed: %s\n", rstat.message.c_str());
    CHECK(rstat.is_ok());
    Status syncst = hipStreamSynchronize(stream) == hipSuccess ? Status::ok() : Status::error(StatusCode::BackendError, "markov sync");
    CHECK(syncst.is_ok());

    std::vector<uint16_t> got_logits(static_cast<size_t>(V));
    int32_t got_tok = 0;
    for (int step = 1; step < B; ++step) {
        CHECK(hipMemcpy(got_logits.data(), d_logits[static_cast<size_t>(step - 1)].p,
                        got_logits.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(&got_tok, d_toks[static_cast<size_t>(step - 1)].p, sizeof(int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess);
        double err2 = 0.0, den = 0.0, max_abs = 0.0;
        for (int v = 0; v < V; ++v) {
            const double g = bf16_to_f32(got_logits[static_cast<size_t>(v)]);
            const double r = ref_logits[static_cast<size_t>(step - 1) * V + v];
            err2 += (g - r) * (g - r);
            den += r * r;
            max_abs = std::max(max_abs, std::fabs(g - r));
        }
        const double rel = std::sqrt(err2) / (std::sqrt(den) + 1e-12);
        std::fprintf(stderr, "  [dflash markov step %d] token gpu=%d ref=%d relL2=%.5f max_abs=%.4f\n",
                     step, got_tok, ref_tokens[static_cast<size_t>(step - 1)], rel, max_abs);
        CHECK(got_tok == ref_tokens[static_cast<size_t>(step - 1)]);
        CHECK(rel < 0.02);
    }
}

void run_context_mix_gpu(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int M = 4, H = 256, T = 4;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<uint16_t>> taps(T, std::vector<uint16_t>(static_cast<size_t>(M) * H));
    for (int t = 0; t < T; ++t)
        for (auto& x : taps[static_cast<size_t>(t)]) x = f32_to_bf16_rn(nd(rng) * 0.8f);
    std::vector<uint16_t> norm_w(static_cast<size_t>(H));
    for (auto& x : norm_w) x = f32_to_bf16_rn(0.8f + 0.4f * std::fabs(nd(rng)));
    std::vector<float> fuse(T);
    for (auto& f : fuse) f = bf16_to_f32(f32_to_bf16_rn(nd(rng)));
    float mx = -1e30f;
    for (float f : fuse) mx = std::max(mx, f);
    float sum_e = 0.0f;
    for (float& f : fuse) { f = std::exp(f - mx); sum_e += f; }
    for (float& f : fuse) f = f / sum_e;
    // Graph scale inputs are BF16, so alpha is rounded to BF16.
    std::vector<uint16_t> alpha_bf(T);
    for (int t = 0; t < T; ++t) alpha_bf[static_cast<size_t>(t)] = f32_to_bf16_rn(fuse[static_cast<size_t>(t)]);

    const float eps = 1e-6f;
    std::vector<uint16_t> ref(static_cast<size_t>(M) * H);
    for (int m = 0; m < M; ++m) {
        std::vector<float> row(static_cast<size_t>(H), 0.0f);
        for (int t = 0; t < T; ++t) {
            const float a = bf16_to_f32(alpha_bf[static_cast<size_t>(t)]);
            for (int h = 0; h < H; ++h) {
                row[static_cast<size_t>(h)] += a * bf16_to_f32(taps[static_cast<size_t>(t)][static_cast<size_t>(m) * H + h]);
            }
        }
        double ss = 0.0;
        for (float v : row) ss += static_cast<double>(v) * v;
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / H + eps));
        for (int h = 0; h < H; ++h) {
            const float y = bf16_round(row[static_cast<size_t>(h)] * inv) * bf16_to_f32(norm_w[static_cast<size_t>(h)]);
            ref[static_cast<size_t>(m) * H + h] = f32_to_bf16_rn(y);
        }
    }

    GraphBuilder gb(opset, "core", 2);
    std::vector<void*> binds;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) {
        CHECK(gb.add_input(name, desc, tid).is_ok());
        binds.push_back(ptr);
    };
    std::vector<DevBuf> dev_taps(T), dev_scales(T);
    std::vector<uint16_t> zeros(static_cast<size_t>(H), 0);
    DevBuf d_zero = dev_from_vec(zeros);
    for (int t = 0; t < T; ++t) {
        dev_taps[static_cast<size_t>(t)] = dev_from_vec(taps[static_cast<size_t>(t)]);
        std::vector<uint16_t> sc(static_cast<size_t>(H), alpha_bf[static_cast<size_t>(t)]);
        dev_scales[static_cast<size_t>(t)] = dev_from_vec(sc);
    }
    DevBuf d_norm = dev_from_vec(norm_w);
    DevBuf d_out;
    CHECK(d_out.alloc(static_cast<size_t>(M) * H * sizeof(uint16_t)));

    uint32_t tap_tid[T];
    uint32_t scale_tid[T];
    for (int t = 0; t < T; ++t) {
        std::string n = "tap" + std::to_string(t);
        bind_in(n, TensorDesc::make_dense(DType::BF16, {M, H}), dev_taps[static_cast<size_t>(t)].p, tap_tid[t]);
        std::string sn = "scale" + std::to_string(t);
        bind_in(sn, TensorDesc::make_dense(DType::BF16, {H}), dev_scales[static_cast<size_t>(t)].p, scale_tid[t]);
    }
    uint32_t t_zero = 0, t_norm = 0;
    bind_in("zero_bias", TensorDesc::make_dense(DType::BF16, {H}), d_zero.p, t_zero);
    bind_in("norm_w", TensorDesc::make_dense(DType::BF16, {H}), d_norm.p, t_norm);

    std::vector<uint32_t> terms;
    for (int t = 0; t < T; ++t) {
        std::vector<uint32_t> o;
        CHECK(gb.add_node("core", "affine_scale", {tap_tid[t], scale_tid[t], t_zero}, 1, AttrMap{}, {}, o).is_ok());
        terms.push_back(o[0]);
    }
    uint32_t acc = terms[0];
    for (int t = 1; t < T; ++t) {
        std::vector<uint32_t> o;
        CHECK(gb.add_node("core", "add", {acc, terms[static_cast<size_t>(t)]}, 1, AttrMap{}, {}, o).is_ok());
        acc = o[0];
    }
    AttrMap na; na.set("eps", static_cast<double>(eps));
    std::vector<uint32_t> ctx;
    CHECK(gb.add_node("core", "inkling_rmsnorm_f32", {acc, t_norm}, 1, na, {}, ctx).is_ok());
    CHECK(gb.mark_output(ctx[0], "ctx").is_ok());
    Graph graph;
    CHECK(gb.finalize(graph).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = false;
    Executable exec;
    Status st = Executable::compile(graph, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[dflash] ctx compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    if (!st.is_ok()) return;
    Bindings bind(exec);
    for (size_t i = 0; i < binds.size(); ++i) CHECK(bind.set_input(static_cast<uint32_t>(i), binds[i]).is_ok());
    CHECK(bind.set_output(0, d_out.p).is_ok());
    Status ctx_run = exec.run(bind, stream);
    if (!ctx_run) std::fprintf(stderr, "[dflash] ctx run failed: %s\n", ctx_run.message.c_str());
    CHECK(ctx_run.is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<uint16_t> got(static_cast<size_t>(M) * H);
    CHECK(hipMemcpy(got.data(), d_out.p, got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
    double err2 = 0.0, den = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = bf16_to_f32(got[i]);
        const double r = bf16_to_f32(ref[i]);
        err2 += (g - r) * (g - r);
        den += r * r;
        max_abs = std::max(max_abs, std::fabs(g - r));
    }
    const double rel = std::sqrt(err2) / (std::sqrt(den) + 1e-12);
    std::fprintf(stderr, "  [dflash ctx mix] relL2=%.6f max_abs=%.6f\n", rel, max_abs);
    CHECK(rel < 0.005);
}

} // namespace

int main() {
    const int dev = select_gfx1201_device();
    if (dev < 0) {
        std::printf("[test_dflash_gpu] SKIP (no gfx1201 device)\n");
        return 0;
    }
    CHECK(hipSetDevice(dev) == hipSuccess);
    OpsetRegistry opset;
    KernelRegistry kernels;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    run_context_mix_gpu(opset, kernels, stream);
    run_markov_chain_gpu(opset, kernels, stream);
    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}
