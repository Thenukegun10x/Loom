#include "loom/graph.hpp"
#include "loom/kv_cache.hpp"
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
#include <random>
#include <string>
#include <vector>

using namespace loom;

namespace {

int pick_gfx1201() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, i) == hipSuccess &&
            std::string(p.gcnArchName).rfind("gfx1201", 0) == 0) {
            return i;
        }
    }
    return 0;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

void build_rope(uint32_t len, uint32_t D, std::vector<uint16_t>& cos_b, std::vector<uint16_t>& sin_b) {
    const uint32_t hd = D / 2u;
    cos_b.resize(static_cast<size_t>(len) * hd);
    sin_b.resize(static_cast<size_t>(len) * hd);
    for (uint32_t p = 0; p < len; ++p) {
        for (uint32_t i = 0; i < hd; ++i) {
            const double freq = 1.0 / std::pow(10000.0, static_cast<double>(2u * i) / static_cast<double>(D));
            const double ang = static_cast<double>(p) * freq;
            cos_b[p * hd + i] = f32_to_bf16(static_cast<float>(std::cos(ang)));
            sin_b[p * hd + i] = f32_to_bf16(static_cast<float>(std::sin(ang)));
        }
    }
}

void test_kv_i8_layout() {
    KvCacheConfig bad;
    bad.num_layers = 1; bad.max_seq_len = 128; bad.num_kv_heads = 2; bad.head_dim = 64; bad.dtype = DType::INT8;
    KvCache bad_kv;
    CHECK(!KvCache::create(bad, bad_kv).is_ok());

    KvCacheConfig cbf, ci8;
    cbf.num_layers = 42; cbf.max_seq_len = 4096; cbf.num_kv_heads = 2; cbf.head_dim = 128; cbf.dtype = DType::BF16;
    ci8 = cbf; ci8.dtype = DType::INT8;
    KvCache kbf, ki8;
    CHECK(KvCache::create(cbf, kbf).is_ok());
    CHECK(KvCache::create(ci8, ki8).is_ok());
    CHECK(ki8.is_int8());
    CHECK(ki8.memory_bytes() < (kbf.memory_bytes() * 55u) / 100u); // <= 55% of BF16 (actually ~53.1%)
    CHECK((reinterpret_cast<uintptr_t>(ki8.layer_k(1)) % 256u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(ki8.layer_v(1)) % 256u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(ki8.layer_k_scale(1)) % 256u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(ki8.layer_v_scale(1)) % 256u) == 0u);
    CHECK(ki8.kv_scale_desc().dtype == DType::FP16 && ki8.kv_scale_desc().dims[2] == 4);
}

void test_rope_append_and_sdpa_i8(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    constexpr int32_t HQ = 16, HKV = 2, D = 128, KV_CAP = 256, M = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<uint16_t> h_cos, h_sin;
    build_rope(KV_CAP, D, h_cos, h_sin);

    auto make_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
        return v;
    };

    // 1. Test rope_kv_append_i8 with masked out-of-range pos_ids + valid slots.
    {
        constexpr int32_t BM = 4;
        KvCacheConfig cfg;
        cfg.num_layers = 1; cfg.max_seq_len = KV_CAP; cfg.num_kv_heads = HKV; cfg.head_dim = D;
        cfg.dtype = DType::INT8; cfg.max_batch_tokens = BM;
        KvCache kv;
        CHECK(KvCache::create(cfg, kv).is_ok());

        // Fill KV cache with sentinel 0x5A so masked writes are detectable.
        const size_t kv_bytes = static_cast<size_t>(KV_CAP) * HKV * D;
        CHECK(hipMemset(kv.layer_k(0), 0x5A, kv_bytes) == hipSuccess);
        CHECK(hipMemset(kv.layer_v(0), 0x5A, kv_bytes) == hipSuccess);

        const auto h_q = make_bf16(BM * HQ * D);
        const auto h_k = make_bf16(BM * HKV * D);
        const auto h_v = make_bf16(BM * HKV * D);
        const int32_t pos_ids[BM] = {3, -1, 7, KV_CAP + 5};
        CHECK(kv.prepare_explicit(pos_ids, BM, 8, stream).is_ok());

        void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_qo = nullptr;
        CHECK(hipMalloc(&d_q, h_q.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_k, h_k.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_v, h_v.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_cos, h_cos.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_sin, h_sin.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_qo, h_q.size() * 2) == hipSuccess);
        CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * 2, hipMemcpyHostToDevice) == hipSuccess);

        GraphBuilder gb(opset, "core", 2);
        uint32_t iq, ik, iv, ics, isn, ipos, ikc, ivc, iks, ivs;
        CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {BM, HQ, D}), iq).is_ok());
        CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {BM, HKV, D}), ik).is_ok());
        CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {BM, HKV, D}), iv).is_ok());
        CHECK(gb.add_input("cos", TensorDesc::make_dense(DType::BF16, {KV_CAP, D / 2}), ics).is_ok());
        CHECK(gb.add_input("sin", TensorDesc::make_dense(DType::BF16, {KV_CAP, D / 2}), isn).is_ok());
        CHECK(gb.add_input("pos", TensorDesc::make_dense(DType::INT32, {BM}), ipos).is_ok());
        CHECK(gb.add_input("kc", kv.kv_desc(), ikc).is_ok());
        CHECK(gb.add_input("vc", kv.kv_desc(), ivc).is_ok());
        CHECK(gb.add_input("ks", kv.kv_scale_desc(), iks).is_ok());
        CHECK(gb.add_input("vs", kv.kv_scale_desc(), ivs).is_ok());
        std::vector<uint32_t> qo;
        CHECK(gb.add_node("core", "rope_kv_append_i8", {iq, ik, iv, ics, isn, ipos, ikc, ivc, iks, ivs}, 1, AttrMap{}, {}, qo).is_ok());
        CHECK(gb.mark_output(qo[0], "q_out").is_ok());
        Graph g;
        CHECK(gb.finalize(g).is_ok());
        CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
        Executable ex;
        CHECK(Executable::compile(g, opset, kernels, opts, ex).is_ok());
        Bindings b(ex);
        void* ins[10] = {d_q, d_k, d_v, d_cos, d_sin, kv.pos_ids_ptr(),
                         kv.layer_k(0), kv.layer_v(0), kv.layer_k_scale(0), kv.layer_v_scale(0)};
        for (uint32_t i = 0; i < 10; ++i) CHECK(b.set_input(i, ins[i]).is_ok());
        CHECK(b.set_output(0, d_qo).is_ok());
        CHECK(ex.run(b, stream).is_ok());
        CHECK(hipStreamSynchronize(stream) == hipSuccess);

        std::vector<int8_t> got_k(kv_bytes), got_v(kv_bytes);
        std::vector<uint16_t> got_ks(static_cast<size_t>(KV_CAP) * HKV * 4), got_vs(got_ks.size());
        CHECK(hipMemcpy(got_k.data(), kv.layer_k(0), kv_bytes, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(got_v.data(), kv.layer_v(0), kv_bytes, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(got_ks.data(), kv.layer_k_scale(0), got_ks.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(got_vs.data(), kv.layer_v_scale(0), got_vs.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);

        // Verify untouched sentinel row 0, 2, 4, 8 remained 0x5A.
        for (int row : {0, 2, 4, 8}) {
            for (int c = 0; c < HKV * D; ++c) {
                CHECK(static_cast<uint8_t>(got_k[row * HKV * D + c]) == 0x5Au);
                CHECK(static_cast<uint8_t>(got_v[row * HKV * D + c]) == 0x5Au);
            }
        }
        // Verify valid rows 3 and 7 reconstruct K (post-RoPE) and V accurately.
        for (int idx : {0, 2}) {
            const int pos = pos_ids[idx];
            for (int h = 0; h < HKV; ++h) {
                std::vector<float> v_ref(D), v_got(D), k_ref(D), k_got(D);
                for (int d = 0; d < 64; ++d) {
                    const float c = bf16_to_f32(h_cos[pos * 64 + d]);
                    const float s = bf16_to_f32(h_sin[pos * 64 + d]);
                    const float x0 = bf16_to_f32(h_k[(idx * HKV + h) * D + d]);
                    const float x1 = bf16_to_f32(h_k[(idx * HKV + h) * D + d + 64]);
                    k_ref[d] = x0 * c - x1 * s;
                    k_ref[d + 64] = x1 * c + x0 * s;
                }
                for (int d = 0; d < D; ++d) {
                    v_ref[d] = bf16_to_f32(h_v[(idx * HKV + h) * D + d]);
                    const float ks = f16_to_f32(got_ks[(pos * HKV + h) * 4 + (d / 32)]);
                    const float vs = f16_to_f32(got_vs[(pos * HKV + h) * 4 + (d / 32)]);
                    k_got[d] = static_cast<float>(got_k[(pos * HKV + h) * D + d]) * ks;
                    v_got[d] = static_cast<float>(got_v[(pos * HKV + h) * D + d]) * vs;
                }
                CHECK(cosine_sim(k_ref, k_got) > 0.9999f);
                CHECK(cosine_sim(v_ref, v_got) > 0.9999f);
            }
        }
        (void)hipFree(d_qo); (void)hipFree(d_sin); (void)hipFree(d_cos);
        (void)hipFree(d_v); (void)hipFree(d_k); (void)hipFree(d_q);
    }

    // 2. Test M=128 prefill append + sdpa_kv_i8 (M=128) + M=1 decode (v_dot4_i32_iu8!) vs CPU FP32 ref.
    {
        KvCacheConfig cfg;
        cfg.num_layers = 1; cfg.max_seq_len = KV_CAP; cfg.num_kv_heads = HKV; cfg.head_dim = D;
        cfg.dtype = DType::INT8; cfg.max_batch_tokens = M;
        KvCache kv;
        CHECK(KvCache::create(cfg, kv).is_ok());

        const auto h_q = make_bf16(M * HQ * D);
        const auto h_k = make_bf16(M * HKV * D);
        const auto h_v = make_bf16(M * HKV * D);
        const auto h_qd = make_bf16(1 * HQ * D);
        CHECK(kv.prepare_step(0, M, M, stream).is_ok());

        void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_cos = nullptr, *d_sin = nullptr;
        void *d_qo = nullptr, *d_po = nullptr, *d_qd = nullptr, *d_do = nullptr;
        CHECK(hipMalloc(&d_q, h_q.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_k, h_k.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_v, h_v.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_cos, h_cos.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_sin, h_sin.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_qo, h_q.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_po, h_q.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_qd, h_qd.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&d_do, h_qd.size() * 2) == hipSuccess);
        CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_qd, h_qd.data(), h_qd.size() * 2, hipMemcpyHostToDevice) == hipSuccess);

        CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
        // Prefill graph: rope_kv_append_i8 + sdpa_kv_i8 (M=128)
        {
            GraphBuilder gb(opset, "core", 2);
            uint32_t iq, ik, iv, ics, isn, ipos, iseq, ikc, ivc, iks, ivs;
            CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {M, HQ, D}), iq).is_ok());
            CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {M, HKV, D}), ik).is_ok());
            CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {M, HKV, D}), iv).is_ok());
            CHECK(gb.add_input("cos", TensorDesc::make_dense(DType::BF16, {KV_CAP, D / 2}), ics).is_ok());
            CHECK(gb.add_input("sin", TensorDesc::make_dense(DType::BF16, {KV_CAP, D / 2}), isn).is_ok());
            CHECK(gb.add_input("pos", TensorDesc::make_dense(DType::INT32, {M}), ipos).is_ok());
            CHECK(gb.add_input("seq", TensorDesc::make_dense(DType::INT32, {1}), iseq).is_ok());
            CHECK(gb.add_input("kc", kv.kv_desc(), ikc).is_ok());
            CHECK(gb.add_input("vc", kv.kv_desc(), ivc).is_ok());
            CHECK(gb.add_input("ks", kv.kv_scale_desc(), iks).is_ok());
            CHECK(gb.add_input("vs", kv.kv_scale_desc(), ivs).is_ok());
            std::vector<uint32_t> qo, ao;
            CHECK(gb.add_node("core", "rope_kv_append_i8", {iq, ik, iv, ics, isn, ipos, ikc, ivc, iks, ivs}, 1, AttrMap{}, {}, qo).is_ok());
            AttrMap sa; sa.set("causal", true); sa.set("scale", 0.0);
            CHECK(gb.add_node("core", "sdpa_kv_i8", {qo[0], ikc, ivc, iks, ivs, iseq}, 1, sa, {}, ao).is_ok());
            CHECK(gb.mark_output(ao[0], "out").is_ok());
            Graph g; CHECK(gb.finalize(g).is_ok());
            Executable ex; CHECK(Executable::compile(g, opset, kernels, opts, ex).is_ok());
            Bindings b(ex);
            void* ins[11] = {d_q, d_k, d_v, d_cos, d_sin, kv.pos_ids_ptr(), kv.seq_len_ptr(),
                             kv.layer_k(0), kv.layer_v(0), kv.layer_k_scale(0), kv.layer_v_scale(0)};
            for (uint32_t i = 0; i < 11; ++i) CHECK(b.set_input(i, ins[i]).is_ok());
            CHECK(b.set_output(0, d_po).is_ok());
            CHECK(ex.run(b, stream).is_ok());
            CHECK(hipStreamSynchronize(stream) == hipSuccess);
        }
        // Decode graph: sdpa_kv_i8 (M=1, uses v_dot4_i32_iu8!)
        {
            GraphBuilder gb(opset, "core", 2);
            uint32_t iq, iseq, ikc, ivc, iks, ivs;
            CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {1, HQ, D}), iq).is_ok());
            CHECK(gb.add_input("kc", kv.kv_desc(), ikc).is_ok());
            CHECK(gb.add_input("vc", kv.kv_desc(), ivc).is_ok());
            CHECK(gb.add_input("ks", kv.kv_scale_desc(), iks).is_ok());
            CHECK(gb.add_input("vs", kv.kv_scale_desc(), ivs).is_ok());
            CHECK(gb.add_input("seq", TensorDesc::make_dense(DType::INT32, {1}), iseq).is_ok());
            std::vector<uint32_t> ao;
            CHECK(gb.add_node("core", "sdpa_kv_i8", {iq, ikc, ivc, iks, ivs, iseq}, 1, AttrMap{}, {}, ao).is_ok());
            CHECK(gb.mark_output(ao[0], "out").is_ok());
            Graph g; CHECK(gb.finalize(g).is_ok());
            Executable ex; CHECK(Executable::compile(g, opset, kernels, opts, ex).is_ok());
            Bindings b(ex);
            void* ins[6] = {d_qd, kv.layer_k(0), kv.layer_v(0), kv.layer_k_scale(0), kv.layer_v_scale(0), kv.seq_len_ptr()};
            for (uint32_t i = 0; i < 6; ++i) CHECK(b.set_input(i, ins[i]).is_ok());
            CHECK(b.set_output(0, d_do).is_ok());
            CHECK(ex.run(b, stream).is_ok());
            CHECK(hipStreamSynchronize(stream) == hipSuccess);
        }

        // Pull back dequantized K/V & verify both decode (M=1) and prefill (M=128) against CPU FP32 ref.
        std::vector<int8_t> hk_i8(static_cast<size_t>(M) * HKV * D), hv_i8(hk_i8.size());
        std::vector<uint16_t> hks(static_cast<size_t>(M) * HKV * 4), hvs(hks.size());
        std::vector<uint16_t> h_do(HQ * D), h_po(M * HQ * D);
        CHECK(hipMemcpy(hk_i8.data(), kv.layer_k(0), hk_i8.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(hv_i8.data(), kv.layer_v(0), hv_i8.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(hks.data(), kv.layer_k_scale(0), hks.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(hvs.data(), kv.layer_v_scale(0), hvs.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(h_do.data(), d_do, h_do.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(h_po.data(), d_po, h_po.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);

        std::vector<float> kf(M * HKV * D), vf(M * HKV * D);
        for (int t = 0; t < M; ++t) {
            for (int h = 0; h < HKV; ++h) {
                for (int d = 0; d < D; ++d) {
                    const size_t i = (t * HKV + h) * D + d;
                    const size_t si = (t * HKV + h) * 4 + (d / 32);
                    kf[i] = static_cast<float>(hk_i8[i]) * f16_to_f32(hks[si]);
                    vf[i] = static_cast<float>(hv_i8[i]) * f16_to_f32(hvs[si]);
                }
            }
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        // Decode M=1 vs exact FP32 attention over dequantized INT8 KV (checks Q-i8 dot4 accuracy!).
        std::vector<float> d_ref(HQ * D, 0.0f), d_got(HQ * D, 0.0f);
        for (int h = 0; h < HQ; ++h) {
            const int hkv = h / (HQ / HKV);
            std::vector<float> sc(M);
            float mx = -1e30f;
            for (int t = 0; t < M; ++t) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += bf16_to_f32(h_qd[h * D + d]) * kf[(t * HKV + hkv) * D + d];
                }
                sc[t] = dot * scale;
                mx = std::max(mx, sc[t]);
            }
            float sum = 0.0f;
            for (int t = 0; t < M; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int t = 0; t < M; ++t) acc += (sc[t] / sum) * vf[(t * HKV + hkv) * D + d];
                d_ref[h * D + d] = acc;
                d_got[h * D + d] = bf16_to_f32(h_do[h * D + d]);
            }
        }
        const float dec_cos = cosine_sim(d_ref, d_got);
        std::printf("[test_kv_i8] decode(M=1, dot4) cos=%.6f\n", dec_cos);
        CHECK(dec_cos > 0.9990f);

        // Prefill M=128 last row spot-check vs CPU FP32 causal attention (also uses rotated Q).
        std::vector<float> p_ref(HQ * D, 0.0f), p_got(HQ * D, 0.0f);
        const int qi = M - 1;
        for (int h = 0; h < HQ; ++h) {
            const int hkv = h / (HQ / HKV);
            float q_rot[D];
            for (int d = 0; d < 64; ++d) {
                const float c = bf16_to_f32(h_cos[qi * 64 + d]);
                const float s = bf16_to_f32(h_sin[qi * 64 + d]);
                const float x0 = bf16_to_f32(h_q[(qi * HQ + h) * D + d]);
                const float x1 = bf16_to_f32(h_q[(qi * HQ + h) * D + d + 64]);
                q_rot[d] = x0 * c - x1 * s;
                q_rot[d + 64] = x1 * c + x0 * s;
            }
            std::vector<float> sc(M);
            float mx = -1e30f;
            for (int t = 0; t < M; ++t) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += q_rot[d] * kf[(t * HKV + hkv) * D + d];
                sc[t] = dot * scale;
                mx = std::max(mx, sc[t]);
            }
            float sum = 0.0f;
            for (int t = 0; t < M; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int t = 0; t < M; ++t) acc += (sc[t] / sum) * vf[(t * HKV + hkv) * D + d];
                p_ref[h * D + d] = acc;
                p_got[h * D + d] = bf16_to_f32(h_po[(qi * HQ + h) * D + d]);
            }
        }
        const float pf_cos = cosine_sim(p_ref, p_got);
        std::printf("[test_kv_i8] prefill(M=128) last-row cos=%.6f\n", pf_cos);
        CHECK(pf_cos > 0.9990f);

        (void)hipFree(d_do); (void)hipFree(d_qd); (void)hipFree(d_po); (void)hipFree(d_qo);
        (void)hipFree(d_sin); (void)hipFree(d_cos); (void)hipFree(d_v); (void)hipFree(d_k); (void)hipFree(d_q);
    }
}

void bench_decode_bf16_vs_i8(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    constexpr int32_t HQ = 16, HKV = 2, D = 128;
    std::printf("\n=== Isolated Decode Kernel Bench: BF16 vs INT8 (v_dot4_i32_iu8) ===\n");
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    for (int32_t kv_cap : {1024, 2048, 4096, 8192, 16384, 32768, 65536}) {
        KvCacheConfig cbf, ci8;
        cbf.num_layers = 1; cbf.max_seq_len = kv_cap; cbf.num_kv_heads = HKV; cbf.head_dim = D; cbf.dtype = DType::BF16;
        ci8 = cbf; ci8.dtype = DType::INT8;
        KvCache kbf, ki8;
        if (!KvCache::create(cbf, kbf) || !KvCache::create(ci8, ki8)) continue;
        (void)kbf.prepare_step(0, kv_cap, 0, stream);
        (void)ki8.prepare_step(0, kv_cap, 0, stream);

        void *d_q = nullptr, *d_y = nullptr;
        (void)hipMalloc(&d_q, HQ * D * 2);
        (void)hipMalloc(&d_y, HQ * D * 2);
        std::vector<uint16_t> hq(HQ * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        (void)hipMemcpy(d_q, hq.data(), hq.size() * 2, hipMemcpyHostToDevice);
        // Fill with pseudo-random bytes (uniform hipMemset triggers RDNA4 compression artifacts).
        std::vector<uint8_t> rbuf(1u << 20);
        for (size_t i = 0; i < rbuf.size(); ++i) rbuf[i] = static_cast<uint8_t>((rng() & 0x7Fu) | 0x01u);
        auto fill_rand = [&](void* dst, size_t nbytes) {
            size_t off = 0;
            while (off < nbytes) {
                const size_t n = std::min(rbuf.size(), nbytes - off);
                (void)hipMemcpy(static_cast<uint8_t*>(dst) + off, rbuf.data(), n, hipMemcpyHostToDevice);
                off += n;
            }
        };
        fill_rand(kbf.layer_k(0), static_cast<size_t>(kv_cap) * HKV * D * 2);
        fill_rand(kbf.layer_v(0), static_cast<size_t>(kv_cap) * HKV * D * 2);
        fill_rand(ki8.layer_k(0), static_cast<size_t>(kv_cap) * HKV * D);
        fill_rand(ki8.layer_v(0), static_cast<size_t>(kv_cap) * HKV * D);
        (void)hipMemset(ki8.layer_k_scale(0), 0x2C, static_cast<size_t>(kv_cap) * HKV * 4 * 2);
        (void)hipMemset(ki8.layer_v_scale(0), 0x2C, static_cast<size_t>(kv_cap) * HKV * 4 * 2);

        CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;

        auto time_exec = [&](Executable& ex, Bindings& b) -> double {
            (void)ex.capture(b, stream);
            for (int w = 0; w < 10; ++w) (void)ex.run(b, stream);
            (void)hipStreamSynchronize(stream);
            hipEvent_t s = nullptr, e = nullptr;
            (void)hipEventCreate(&s); (void)hipEventCreate(&e);
            constexpr int R = 40;
            (void)hipEventRecord(s, stream);
            for (int r = 0; r < R; ++r) (void)ex.run(b, stream);
            (void)hipEventRecord(e, stream);
            (void)hipEventSynchronize(e);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, s, e);
            (void)hipEventDestroy(s); (void)hipEventDestroy(e);
            return (ms * 1000.0) / R;
        };

        // BF16
        double bf_us = 0.0, i8_us = 0.0;
        {
            GraphBuilder gb(opset, "core", 2);
            uint32_t iq, ikc, ivc, iseq;
            (void)gb.add_input("q", TensorDesc::make_dense(DType::BF16, {1, HQ, D}), iq);
            (void)gb.add_input("kc", kbf.kv_desc(), ikc);
            (void)gb.add_input("vc", kbf.kv_desc(), ivc);
            (void)gb.add_input("seq", TensorDesc::make_dense(DType::INT32, {1}), iseq);
            std::vector<uint32_t> ao;
            (void)gb.add_node("core", "sdpa", {iq, ikc, ivc, iseq}, 1, AttrMap{}, {}, ao);
            (void)gb.mark_output(ao[0], "y");
            Graph g; (void)gb.finalize(g);
            Executable ex; (void)Executable::compile(g, opset, kernels, opts, ex);
            Bindings b(ex);
            (void)b.set_input(0, d_q); (void)b.set_input(1, kbf.layer_k(0));
            (void)b.set_input(2, kbf.layer_v(0)); (void)b.set_input(3, kbf.seq_len_ptr());
            (void)b.set_output(0, d_y);
            bf_us = time_exec(ex, b);
        }
        // INT8
        {
            GraphBuilder gb(opset, "core", 2);
            uint32_t iq, ikc, ivc, iks, ivs, iseq;
            (void)gb.add_input("q", TensorDesc::make_dense(DType::BF16, {1, HQ, D}), iq);
            (void)gb.add_input("kc", ki8.kv_desc(), ikc);
            (void)gb.add_input("vc", ki8.kv_desc(), ivc);
            (void)gb.add_input("ks", ki8.kv_scale_desc(), iks);
            (void)gb.add_input("vs", ki8.kv_scale_desc(), ivs);
            (void)gb.add_input("seq", TensorDesc::make_dense(DType::INT32, {1}), iseq);
            std::vector<uint32_t> ao;
            (void)gb.add_node("core", "sdpa_kv_i8", {iq, ikc, ivc, iks, ivs, iseq}, 1, AttrMap{}, {}, ao);
            (void)gb.mark_output(ao[0], "y");
            Graph g; (void)gb.finalize(g);
            Executable ex; (void)Executable::compile(g, opset, kernels, opts, ex);
            Bindings b(ex);
            (void)b.set_input(0, d_q); (void)b.set_input(1, ki8.layer_k(0));
            (void)b.set_input(2, ki8.layer_v(0)); (void)b.set_input(3, ki8.layer_k_scale(0));
            (void)b.set_input(4, ki8.layer_v_scale(0)); (void)b.set_input(5, ki8.seq_len_ptr());
            (void)b.set_output(0, d_y);
            i8_us = time_exec(ex, b);
        }
        const double bf_gb = (static_cast<double>(kv_cap) * HKV * D * 4.0) / 1e9 / (bf_us / 1e6);
        const double i8_gb = (static_cast<double>(kv_cap) * HKV * (D * 2.0 + 16.0)) / 1e9 / (i8_us / 1e6);
        std::printf("  KV=%5d | bf16=%6.2f us (%5.1f GB/s) | int8=%6.2f us (%5.1f GB/s) | speedup=%.2fx\n",
                    kv_cap, bf_us, bf_gb, i8_us, i8_gb, bf_us / i8_us);
        (void)hipFree(d_y); (void)hipFree(d_q);
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }
    const int dev = pick_gfx1201();
    CHECK(dev >= 0);
    CHECK(hipSetDevice(dev) == hipSuccess);

    test_kv_i8_layout();

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    test_rope_append_and_sdpa_i8(opset, kernels, stream);
    if (do_bench) {
        bench_decode_bf16_vs_i8(opset, kernels, stream);
    }
    (void)hipStreamDestroy(stream);
    kernels.unload_modules();
    TEST_MAIN_END();
}
