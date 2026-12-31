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
#include <fstream>
#include <memory>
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
                std::printf("Selected HIP device %d: %s (%s)\n", i, prop.name, prop.gcnArchName);
                return i;
            }
        }
    }
    return -1;
}

bool hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}

bool read_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

bool write_bytes(const std::string& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    return static_cast<bool>(out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes)));
}

int test_page_pool() {
    KvPagePool pool(4, 16);
    CHECK(pool.total_pages() == 4 && pool.free_pages() == 4 && pool.used_pages() == 0);

    KvSequenceTable s0, s1;
    CHECK(s0.ensure_capacity(pool, 33).is_ok()); // ceil(33/16) = 3 pages
    s0.set_seq_len(33);
    CHECK(s0.block_table().size() == 3);
    CHECK(s0.block_table()[0] == 0 && s0.block_table()[1] == 1 && s0.block_table()[2] == 2);
    CHECK(pool.free_pages() == 1 && pool.used_pages() == 3);

    // Exhaustion must fail cleanly without leaking the remaining page.
    std::vector<uint32_t> bad;
    CHECK(!pool.allocate(2, bad).is_ok());
    CHECK(pool.free_pages() == 1);

    // Zero-copy prefix fork increments refcounts on all shared pages.
    CHECK(s1.fork_from(s0, pool).is_ok());
    CHECK(pool.refcount(0) == 2 && pool.refcount(1) == 2 && pool.refcount(2) == 2);
    CHECK(s1.ensure_capacity(pool, 49).is_ok()); // adds page 3
    s1.set_seq_len(49);
    CHECK(pool.free_pages() == 0 && s1.block_table()[3] == 3);

    // Truncating child frees page 3 and drops refcount of page 2 to 1 (parent keeps 0..2).
    CHECK(s1.truncate(pool, 20).is_ok()); // keeps 2 pages (0, 1)
    CHECK(pool.free_pages() == 1 && pool.refcount(2) == 1 && pool.refcount(3) == 0);

    CHECK(s0.release_all(pool).is_ok());
    CHECK(s1.release_all(pool).is_ok());
    CHECK(pool.free_pages() == 4 && pool.used_pages() == 0);
    // Double-release rejected.
    CHECK(!pool.release(0).is_ok());
    std::printf("[PASS] KvPagePool & KvSequenceTable unit checks\n");
    TEST_MAIN_END();
}

Status build_kv_append_graph(const OpsetRegistry& opset,
                             int64_t m,
                             int64_t kv_cap,
                             int64_t hkv,
                             int64_t d,
                             DType dt,
                             Graph& out_graph) {
    GraphBuilder gb(opset, "core", 2);
    uint32_t kn = 0, vn = 0, kc = 0, vc = 0, pos = 0;
    if (Status st = gb.add_input("k_new", TensorDesc::make_dense(dt, {m, hkv, d}), kn); !st) return st;
    if (Status st = gb.add_input("v_new", TensorDesc::make_dense(dt, {m, hkv, d}), vn); !st) return st;
    if (Status st = gb.add_input("k_cache", TensorDesc::make_dense(dt, {kv_cap, hkv, d}), kc); !st) return st;
    if (Status st = gb.add_input("v_cache", TensorDesc::make_dense(dt, {kv_cap, hkv, d}), vc); !st) return st;
    if (Status st = gb.add_input("pos_ids", TensorDesc::make_dense(DType::INT32, {m}), pos); !st) return st;
    std::vector<uint32_t> outs;
    if (Status st = gb.add_node("core", "kv_append", {kn, vn, kc, vc, pos}, 0, AttrMap{}, {}, outs); !st) return st;
    // Graph::finalize requires >=1 declared output; mark kc as external pass-through view.
    if (Status st = gb.mark_output(kc, "k_cache_out"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_decode_step_graph(const OpsetRegistry& opset,
                               int64_t kv_cap,
                               int64_t hq,
                               int64_t hkv,
                               int64_t d,
                               Graph& out_graph) {
    GraphBuilder gb(opset, "core", 2);
    uint32_t q = 0, kn = 0, vn = 0, kc = 0, vc = 0, pos = 0, seq = 0;
    if (Status st = gb.add_input("q", TensorDesc::make_dense(DType::BF16, {1, hq, d}), q); !st) return st;
    if (Status st = gb.add_input("k_new", TensorDesc::make_dense(DType::BF16, {1, hkv, d}), kn); !st) return st;
    if (Status st = gb.add_input("v_new", TensorDesc::make_dense(DType::BF16, {1, hkv, d}), vn); !st) return st;
    if (Status st = gb.add_input("k_cache", TensorDesc::make_dense(DType::BF16, {kv_cap, hkv, d}), kc); !st) return st;
    if (Status st = gb.add_input("v_cache", TensorDesc::make_dense(DType::BF16, {kv_cap, hkv, d}), vc); !st) return st;
    if (Status st = gb.add_input("pos_ids", TensorDesc::make_dense(DType::INT32, {1}), pos); !st) return st;
    if (Status st = gb.add_input("seq_len", TensorDesc::make_dense(DType::INT32, {1}), seq); !st) return st;

    // Deliberately make k_new pass through a deeper chain (add 0 / copy) so sdpa would run
    // BEFORE kv_append if SlotSpec::mutates RAW ordering were missing!
    std::vector<uint32_t> kn_copy, kva_outs, sdpa_outs;
    if (Status st = gb.add_node("core", "copy", {kn}, 1, AttrMap{}, {}, kn_copy); !st) return st;
    if (Status st = gb.add_node("core", "kv_append", {kn_copy[0], vn, kc, vc, pos}, 0, AttrMap{}, {}, kva_outs); !st) return st;
    AttrMap attrs;
    attrs.set("causal", true);
    attrs.set("scale", 0.0);
    if (Status st = gb.add_node("core", "sdpa", {q, kc, vc, seq}, 1, attrs, {}, sdpa_outs); !st) return st;
    if (Status st = gb.mark_output(sdpa_outs[0], "y"); !st) return st;
    return gb.finalize(out_graph);
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

Status build_hybrid_attn_graph(const OpsetRegistry& opset,
                               int64_t m,
                               int64_t hq,
                               int64_t hkv,
                               int64_t d,
                               int64_t kv_cap,
                               int64_t rope_cap,
                               int64_t sliding_window,
                               bool ring,
                               Graph& out_graph) {
    GraphBuilder gb(opset, "core", 2);
    uint32_t q = 0, kn = 0, vn = 0, cs = 0, sn = 0, kc = 0, vc = 0, pos = 0, seq = 0;
    if (Status st = gb.add_input("q", TensorDesc::make_dense(DType::BF16, {m, hq, d}), q); !st) return st;
    if (Status st = gb.add_input("k_new", TensorDesc::make_dense(DType::BF16, {m, hkv, d}), kn); !st) return st;
    if (Status st = gb.add_input("v_new", TensorDesc::make_dense(DType::BF16, {m, hkv, d}), vn); !st) return st;
    if (Status st = gb.add_input("cos", TensorDesc::make_dense(DType::BF16, {rope_cap, d / 2}), cs); !st) return st;
    if (Status st = gb.add_input("sin", TensorDesc::make_dense(DType::BF16, {rope_cap, d / 2}), sn); !st) return st;
    if (Status st = gb.add_input("k_cache", TensorDesc::make_dense(DType::BF16, {kv_cap, hkv, d}), kc); !st) return st;
    if (Status st = gb.add_input("v_cache", TensorDesc::make_dense(DType::BF16, {kv_cap, hkv, d}), vc); !st) return st;
    if (Status st = gb.add_input("pos_ids", TensorDesc::make_dense(DType::INT32, {m}), pos); !st) return st;
    if (Status st = gb.add_input("seq_len", TensorDesc::make_dense(DType::INT32, {1}), seq); !st) return st;

    AttrMap ra;
    ra.set("head_dim", d);
    ra.set("interleaved", false);
    ra.set("ring", ring);
    std::vector<uint32_t> qrot;
    if (Status st = gb.add_node("core", "rope_kv_append", {q, kn, vn, cs, sn, pos, kc, vc}, 1, ra, {}, qrot); !st) return st;

    AttrMap sa;
    sa.set("scale", 0.0);
    sa.set("causal", true);
    sa.set("sliding_window", sliding_window);
    sa.set("ring", ring);
    std::vector<uint32_t> y;
    if (Status st = gb.add_node("core", "sdpa_kv", {qrot[0], kc, vc, seq}, 1, sa, {}, y); !st) return st;
    if (Status st = gb.mark_output(y[0], "y"); !st) return st;
    return gb.finalize(out_graph);
}

int test_ring_kv_parity(const OpsetRegistry& opset, const KernelRegistry& kernels) {
    constexpr int64_t HQ = 8, HKV = 2, D = 128, ROPE_CAP = 192;
    constexpr int64_t SW = 16;
    constexpr int64_t RING_CAP = 80; // >= SW + max_step (64 for the WMMA ring chunk)
    constexpr int64_t FULL_CAP = 192;

    KvCacheConfig rcfg;
    rcfg.num_layers = 1;
    rcfg.max_seq_len = static_cast<uint32_t>(FULL_CAP);
    rcfg.num_kv_heads = static_cast<uint32_t>(HKV);
    rcfg.head_dim = static_cast<uint32_t>(D);
    rcfg.dtype = DType::BF16;
    rcfg.max_batch_tokens = 64;
    rcfg.layer_max_seq = {static_cast<uint32_t>(RING_CAP)};
    rcfg.layer_ring = {1u};

    KvCacheConfig fcfg = rcfg;
    fcfg.layer_max_seq = {static_cast<uint32_t>(FULL_CAP)};
    fcfg.layer_ring = {0u};

    KvCache ring_kv, full_kv;
    CHECK(KvCache::create(rcfg, ring_kv).is_ok());
    CHECK(KvCache::create(fcfg, full_kv).is_ok());
    CHECK(ring_kv.layer_capacity(0) == RING_CAP && ring_kv.layer_is_ring(0));
    CHECK(full_kv.layer_capacity(0) == FULL_CAP && !full_kv.layer_is_ring(0));
    CHECK(ring_kv.layer_kv_desc(0).dims[0] == RING_CAP);
    CHECK(ring_kv.memory_bytes() < full_kv.memory_bytes());

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "ring hipStreamCreate"));

    // Build cos/sin table [ROPE_CAP, D/2] on host.
    std::vector<uint16_t> h_cos(static_cast<size_t>(ROPE_CAP * (D / 2)));
    std::vector<uint16_t> h_sin(h_cos.size());
    for (int64_t p = 0; p < ROPE_CAP; ++p) {
        for (int64_t i = 0; i < D / 2; ++i) {
            const double inv = std::pow(500000.0, -2.0 * static_cast<double>(i) / static_cast<double>(D));
            const double ang = static_cast<double>(p) * inv;
            h_cos[static_cast<size_t>(p * (D / 2) + i)] = f32_to_bf16(static_cast<float>(std::cos(ang)));
            h_sin[static_cast<size_t>(p * (D / 2) + i)] = f32_to_bf16(static_cast<float>(std::sin(ang)));
        }
    }
    void *d_cos = nullptr, *d_sin = nullptr;
    CHECK(hip_ok(hipMalloc(&d_cos, h_cos.size() * 2u), "d_cos"));
    CHECK(hip_ok(hipMalloc(&d_sin, h_sin.size() * 2u), "d_sin"));
    CHECK(hip_ok(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * 2u, hipMemcpyHostToDevice), "H2D cos"));
    CHECK(hip_ok(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * 2u, hipMemcpyHostToDevice), "H2D sin"));

    const size_t max_q_bytes = static_cast<size_t>(64 * HQ * D) * 2u;
    const size_t max_kv_bytes = static_cast<size_t>(64 * HKV * D) * 2u;
    void *d_q = nullptr, *d_kn = nullptr, *d_vn = nullptr, *d_yf = nullptr, *d_yr = nullptr;
    CHECK(hip_ok(hipMalloc(&d_q, max_q_bytes), "d_q"));
    CHECK(hip_ok(hipMalloc(&d_kn, max_kv_bytes), "d_kn"));
    CHECK(hip_ok(hipMalloc(&d_vn, max_kv_bytes), "d_vn"));
    CHECK(hip_ok(hipMalloc(&d_yf, max_q_bytes), "d_yf"));
    CHECK(hip_ok(hipMalloc(&d_yr, max_q_bytes), "d_yr"));

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;

    auto compile_pair = [&](int64_t m, Executable& ef, std::unique_ptr<Bindings>& bf,
                            Executable& er, std::unique_ptr<Bindings>& br) -> bool {
        Graph gf, gr;
        if (!build_hybrid_attn_graph(opset, m, HQ, HKV, D, FULL_CAP, ROPE_CAP, SW, false, gf).is_ok()) return false;
        if (!build_hybrid_attn_graph(opset, m, HQ, HKV, D, RING_CAP, ROPE_CAP, SW, true, gr).is_ok()) return false;
        if (!Executable::compile(gf, opset, kernels, opts, ef).is_ok()) return false;
        if (!Executable::compile(gr, opset, kernels, opts, er).is_ok()) return false;
        bf = std::make_unique<Bindings>(ef);
        br = std::make_unique<Bindings>(er);
        const bool ok =
            bf->set_input(0, d_q).is_ok() && bf->set_input(1, d_kn).is_ok() && bf->set_input(2, d_vn).is_ok() &&
            bf->set_input(3, d_cos).is_ok() && bf->set_input(4, d_sin).is_ok() &&
            bf->set_input(5, full_kv.layer_k(0)).is_ok() && bf->set_input(6, full_kv.layer_v(0)).is_ok() &&
            bf->set_input(7, full_kv.pos_ids_ptr()).is_ok() && bf->set_input(8, full_kv.seq_len_ptr()).is_ok() &&
            bf->set_output(0, d_yf).is_ok() &&
            br->set_input(0, d_q).is_ok() && br->set_input(1, d_kn).is_ok() && br->set_input(2, d_vn).is_ok() &&
            br->set_input(3, d_cos).is_ok() && br->set_input(4, d_sin).is_ok() &&
            br->set_input(5, ring_kv.layer_k(0)).is_ok() && br->set_input(6, ring_kv.layer_v(0)).is_ok() &&
            br->set_input(7, ring_kv.pos_ids_ptr()).is_ok() && br->set_input(8, ring_kv.seq_len_ptr()).is_ok() &&
            br->set_output(0, d_yr).is_ok();
        if (!ok) return false;
        if (!ef.capture(*bf, stream).is_ok()) return false;
        if (!er.capture(*br, stream).is_ok()) return false;
        return true;
    };

    Executable ef16, er16, ef64, er64, ef1, er1;
    std::unique_ptr<Bindings> bf16, br16, bf64, br64, bf1, br1;
    CHECK(compile_pair(16, ef16, bf16, er16, br16));
    CHECK(compile_pair(64, ef64, bf64, er64, br64));
    CHECK(compile_pair(1, ef1, bf1, er1, br1));

    uint32_t rng = 1234567u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>((rng >> 8) & 0xffffu) / 32768.0f) - 1.0f;
    };
    std::vector<uint16_t> hq(max_q_bytes / 2u), hk(max_kv_bytes / 2u), hv(max_kv_bytes / 2u);
    std::vector<uint16_t> yf(max_q_bytes / 2u), yr(max_q_bytes / 2u);

    float max_rel = 0.0f;
    int32_t pos = 0;
    auto run_step = [&](int64_t m) -> bool {
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t h = 0; h < HQ; ++h)
                for (int64_t d = 0; d < D; ++d) hq[static_cast<size_t>((i * HQ + h) * D + d)] = f32_to_bf16(next_f() * 0.25f);
            for (int64_t h = 0; h < HKV; ++h)
                for (int64_t d = 0; d < D; ++d) {
                    hk[static_cast<size_t>((i * HKV + h) * D + d)] = f32_to_bf16(next_f() * 0.25f);
                    hv[static_cast<size_t>((i * HKV + h) * D + d)] = f32_to_bf16(next_f() * 0.25f);
                }
        }
        const size_t qb = static_cast<size_t>(m * HQ * D) * 2u;
        const size_t kvb = static_cast<size_t>(m * HKV * D) * 2u;
        if (hipMemcpyAsync(d_q, hq.data(), qb, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
        if (hipMemcpyAsync(d_kn, hk.data(), kvb, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
        if (hipMemcpyAsync(d_vn, hv.data(), kvb, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
        if (!full_kv.prepare_step(pos, static_cast<int32_t>(m), static_cast<int32_t>(m), stream).is_ok()) return false;
        if (!ring_kv.prepare_step(pos, static_cast<int32_t>(m), static_cast<int32_t>(m), stream).is_ok()) return false;
        Executable& ef = (m == 1) ? ef1 : ((m == 64) ? ef64 : ef16);
        Executable& er = (m == 1) ? er1 : ((m == 64) ? er64 : er16);
        Bindings& bf = *((m == 1) ? bf1 : ((m == 64) ? bf64 : bf16));
        Bindings& br = *((m == 1) ? br1 : ((m == 64) ? br64 : br16));
        if (!ef.run(bf, stream).is_ok()) return false;
        if (!er.run(br, stream).is_ok()) return false;
        if (hipMemcpy(yf.data(), d_yf, qb, hipMemcpyDeviceToHost) != hipSuccess) return false;
        if (hipMemcpy(yr.data(), d_yr, qb, hipMemcpyDeviceToHost) != hipSuccess) return false;
        for (size_t i = 0; i < qb / 2u; ++i) {
            const float a = bf16_to_f32(yf[i]);
            const float b = bf16_to_f32(yr[i]);
            const float den = std::max(1e-3f, std::fabs(a));
            const float rel = std::fabs(a - b) / den;
            if (rel > max_rel) max_rel = rel;
        }
        pos += static_cast<int32_t>(m);
        return true;
    };

    // Chunked prefill (M=16 tiled, M=64 WMMA) across the ring boundary, then decode (M=1 base kernel).
    CHECK(run_step(16)); // pos 0..15
    CHECK(run_step(16)); // pos 16..31
    CHECK(run_step(16)); // pos 32..47
    CHECK(run_step(16)); // pos 48..63
    CHECK(run_step(64)); // pos 64..127 (WMMA ring, wraps ring cap 80)
    for (int i = 0; i < 8; ++i) CHECK(run_step(1));
    std::printf("[ring_kv] max rel err vs full cache = %.6g\n", max_rel);
    CHECK(max_rel < 0.02f);

    (void)hipFree(d_cos);
    (void)hipFree(d_sin);
    (void)hipFree(d_q);
    (void)hipFree(d_kn);
    (void)hipFree(d_vn);
    (void)hipFree(d_yf);
    (void)hipFree(d_yr);
    (void)hipStreamDestroy(stream);
    std::printf("[PASS] KvCache ring-capacity hybrid SWA append + attention parity\n");
    return 0;
}

Status build_hybrid_attn_i8_graph(const OpsetRegistry& opset,
                                  int64_t m,
                                  int64_t hq,
                                  int64_t hkv,
                                  int64_t d,
                                  int64_t kv_cap,
                                  int64_t rope_cap,
                                  int64_t sliding_window,
                                  bool ring,
                                  Graph& out_graph) {
    GraphBuilder gb(opset, "core", 2);
    uint32_t q = 0, kn = 0, vn = 0, cs = 0, sn = 0, kc = 0, vc = 0;
    uint32_t ks = 0, vs = 0, pos = 0, seq = 0;
    if (Status st = gb.add_input("q", TensorDesc::make_dense(DType::BF16, {m, hq, d}), q); !st) return st;
    if (Status st = gb.add_input("k_new", TensorDesc::make_dense(DType::BF16, {m, hkv, d}), kn); !st) return st;
    if (Status st = gb.add_input("v_new", TensorDesc::make_dense(DType::BF16, {m, hkv, d}), vn); !st) return st;
    if (Status st = gb.add_input("cos", TensorDesc::make_dense(DType::BF16, {rope_cap, d / 2}), cs); !st) return st;
    if (Status st = gb.add_input("sin", TensorDesc::make_dense(DType::BF16, {rope_cap, d / 2}), sn); !st) return st;
    if (Status st = gb.add_input("k_cache", TensorDesc::make_dense(DType::INT8, {kv_cap, hkv, d}), kc); !st) return st;
    if (Status st = gb.add_input("v_cache", TensorDesc::make_dense(DType::INT8, {kv_cap, hkv, d}), vc); !st) return st;
    if (Status st = gb.add_input("k_scale", TensorDesc::make_dense(DType::FP16, {kv_cap, hkv, 4}), ks); !st) return st;
    if (Status st = gb.add_input("v_scale", TensorDesc::make_dense(DType::FP16, {kv_cap, hkv, 4}), vs); !st) return st;
    if (Status st = gb.add_input("pos_ids", TensorDesc::make_dense(DType::INT32, {m}), pos); !st) return st;
    if (Status st = gb.add_input("seq_len", TensorDesc::make_dense(DType::INT32, {1}), seq); !st) return st;

    AttrMap ra;
    ra.set("head_dim", d);
    ra.set("interleaved", false);
    ra.set("ring", ring);
    std::vector<uint32_t> qrot;
    if (Status st = gb.add_node("core", "rope_kv_append_i8",
                                {q, kn, vn, cs, sn, pos, kc, vc, ks, vs}, 1, ra, {}, qrot); !st) return st;

    AttrMap sa;
    sa.set("scale", 0.0);
    sa.set("causal", true);
    sa.set("sliding_window", sliding_window);
    sa.set("ring", ring);
    std::vector<uint32_t> y;
    if (Status st = gb.add_node("core", "sdpa_kv_i8", {qrot[0], kc, vc, ks, vs, seq}, 1, sa, {}, y); !st) return st;
    if (Status st = gb.mark_output(y[0], "y"); !st) return st;
    return gb.finalize(out_graph);
}

int test_ring_kv_i8_parity(const OpsetRegistry& opset, const KernelRegistry& kernels) {
    constexpr int64_t HQ = 8, HKV = 2, D = 128, ROPE_CAP = 96;
    constexpr int64_t SW = 16;
    constexpr int64_t RING_CAP = 48;
    constexpr int64_t FULL_CAP = 96;

    KvCacheConfig rcfg;
    rcfg.num_layers = 1;
    rcfg.max_seq_len = static_cast<uint32_t>(FULL_CAP);
    rcfg.num_kv_heads = static_cast<uint32_t>(HKV);
    rcfg.head_dim = static_cast<uint32_t>(D);
    rcfg.dtype = DType::INT8;
    rcfg.max_batch_tokens = 16;
    rcfg.layer_max_seq = {static_cast<uint32_t>(RING_CAP)};
    rcfg.layer_ring = {1u};
    KvCacheConfig fcfg = rcfg;
    fcfg.layer_max_seq = {static_cast<uint32_t>(FULL_CAP)};
    fcfg.layer_ring = {0u};

    KvCache ring_kv, full_kv;
    CHECK(KvCache::create(rcfg, ring_kv).is_ok());
    CHECK(KvCache::create(fcfg, full_kv).is_ok());
    CHECK(ring_kv.layer_kv_desc(0).dtype == DType::INT8);
    CHECK(ring_kv.layer_kv_scale_desc(0).dims[0] == RING_CAP);

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "ring i8 hipStreamCreate"));

    std::vector<uint16_t> h_cos(static_cast<size_t>(ROPE_CAP * (D / 2)));
    std::vector<uint16_t> h_sin(h_cos.size());
    for (int64_t p = 0; p < ROPE_CAP; ++p) {
        for (int64_t i = 0; i < D / 2; ++i) {
            const double inv = std::pow(500000.0, -2.0 * static_cast<double>(i) / static_cast<double>(D));
            const double ang = static_cast<double>(p) * inv;
            h_cos[static_cast<size_t>(p * (D / 2) + i)] = f32_to_bf16(static_cast<float>(std::cos(ang)));
            h_sin[static_cast<size_t>(p * (D / 2) + i)] = f32_to_bf16(static_cast<float>(std::sin(ang)));
        }
    }
    void *d_cos = nullptr, *d_sin = nullptr;
    CHECK(hip_ok(hipMalloc(&d_cos, h_cos.size() * 2u), "d_cos"));
    CHECK(hip_ok(hipMalloc(&d_sin, h_sin.size() * 2u), "d_sin"));
    CHECK(hip_ok(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * 2u, hipMemcpyHostToDevice), "H2D cos"));
    CHECK(hip_ok(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * 2u, hipMemcpyHostToDevice), "H2D sin"));

    const size_t max_q_bytes = static_cast<size_t>(16 * HQ * D) * 2u;
    const size_t max_kv_bytes = static_cast<size_t>(16 * HKV * D) * 2u;
    void *d_q = nullptr, *d_kn = nullptr, *d_vn = nullptr, *d_yf = nullptr, *d_yr = nullptr;
    CHECK(hip_ok(hipMalloc(&d_q, max_q_bytes), "d_q"));
    CHECK(hip_ok(hipMalloc(&d_kn, max_kv_bytes), "d_kn"));
    CHECK(hip_ok(hipMalloc(&d_vn, max_kv_bytes), "d_vn"));
    CHECK(hip_ok(hipMalloc(&d_yf, max_q_bytes), "d_yf"));
    CHECK(hip_ok(hipMalloc(&d_yr, max_q_bytes), "d_yr"));

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;

    auto compile_pair = [&](int64_t m, Executable& ef, std::unique_ptr<Bindings>& bf,
                            Executable& er, std::unique_ptr<Bindings>& br) -> bool {
        Graph gf, gr;
        if (!build_hybrid_attn_i8_graph(opset, m, HQ, HKV, D, FULL_CAP, ROPE_CAP, SW, false, gf).is_ok()) return false;
        if (!build_hybrid_attn_i8_graph(opset, m, HQ, HKV, D, RING_CAP, ROPE_CAP, SW, true, gr).is_ok()) return false;
        if (!Executable::compile(gf, opset, kernels, opts, ef).is_ok()) return false;
        if (!Executable::compile(gr, opset, kernels, opts, er).is_ok()) return false;
        bf = std::make_unique<Bindings>(ef);
        br = std::make_unique<Bindings>(er);
        auto bind_one = [&](Bindings& b, KvCache& kv, void* y) -> bool {
            return b.set_input(0, d_q).is_ok() && b.set_input(1, d_kn).is_ok() && b.set_input(2, d_vn).is_ok() &&
                   b.set_input(3, d_cos).is_ok() && b.set_input(4, d_sin).is_ok() &&
                   b.set_input(5, kv.layer_k(0)).is_ok() && b.set_input(6, kv.layer_v(0)).is_ok() &&
                   b.set_input(7, kv.layer_k_scale(0)).is_ok() && b.set_input(8, kv.layer_v_scale(0)).is_ok() &&
                   b.set_input(9, kv.pos_ids_ptr()).is_ok() && b.set_input(10, kv.seq_len_ptr()).is_ok() &&
                   b.set_output(0, y).is_ok();
        };
        if (!bind_one(*bf, full_kv, d_yf) || !bind_one(*br, ring_kv, d_yr)) return false;
        if (!ef.capture(*bf, stream).is_ok()) return false;
        if (!er.capture(*br, stream).is_ok()) return false;
        return true;
    };

    Executable ef16, er16, ef1, er1;
    std::unique_ptr<Bindings> bf16, br16, bf1, br1;
    CHECK(compile_pair(16, ef16, bf16, er16, br16));
    CHECK(compile_pair(1, ef1, bf1, er1, br1));

    uint32_t rng = 7654321u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>((rng >> 8) & 0xffffu) / 32768.0f) - 1.0f;
    };
    std::vector<uint16_t> hq(max_q_bytes / 2u), hk(max_kv_bytes / 2u), hv(max_kv_bytes / 2u);
    std::vector<uint16_t> yf(max_q_bytes / 2u), yr(max_q_bytes / 2u);

    double max_l2 = 0.0;
    int32_t pos = 0;
    auto run_step = [&](int64_t m) -> bool {
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t h = 0; h < HQ; ++h)
                for (int64_t d = 0; d < D; ++d)
                    hq[static_cast<size_t>((i * HQ + h) * D + d)] = f32_to_bf16(next_f() * 0.25f);
            for (int64_t h = 0; h < HKV; ++h)
                for (int64_t d = 0; d < D; ++d) {
                    hk[static_cast<size_t>((i * HKV + h) * D + d)] = f32_to_bf16(next_f() * 0.25f);
                    hv[static_cast<size_t>((i * HKV + h) * D + d)] = f32_to_bf16(next_f() * 0.25f);
                }
        }
        const size_t qb = static_cast<size_t>(m * HQ * D) * 2u;
        const size_t kvb = static_cast<size_t>(m * HKV * D) * 2u;
        if (hipMemcpyAsync(d_q, hq.data(), qb, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
        if (hipMemcpyAsync(d_kn, hk.data(), kvb, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
        if (hipMemcpyAsync(d_vn, hv.data(), kvb, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
        if (!full_kv.prepare_step(pos, static_cast<int32_t>(m), static_cast<int32_t>(m), stream).is_ok()) return false;
        if (!ring_kv.prepare_step(pos, static_cast<int32_t>(m), static_cast<int32_t>(m), stream).is_ok()) return false;
        Executable& ef = (m == 1) ? ef1 : ef16;
        Executable& er = (m == 1) ? er1 : er16;
        Bindings& bf = *((m == 1) ? bf1 : bf16);
        Bindings& br = *((m == 1) ? br1 : br16);
        if (!ef.run(bf, stream).is_ok()) return false;
        if (!er.run(br, stream).is_ok()) return false;
        if (hipMemcpy(yf.data(), d_yf, qb, hipMemcpyDeviceToHost) != hipSuccess) return false;
        if (hipMemcpy(yr.data(), d_yr, qb, hipMemcpyDeviceToHost) != hipSuccess) return false;
        double sq_diff = 0.0, sq_ref = 0.0;
        for (size_t i = 0; i < qb / 2u; ++i) {
            const float a = bf16_to_f32(yf[i]);
            const float b = bf16_to_f32(yr[i]);
            sq_diff += static_cast<double>(a - b) * (a - b);
            sq_ref += static_cast<double>(a) * a;
        }
        const double l2 = std::sqrt(sq_diff / std::max(sq_ref, 1e-12));
        if (l2 > max_l2) max_l2 = l2;
        pos += static_cast<int32_t>(m);
        return true;
    };

    CHECK(run_step(16));
    CHECK(run_step(16));
    CHECK(run_step(16));
    CHECK(run_step(16)); // wraps ring cap 48
    for (int i = 0; i < 8; ++i) CHECK(run_step(1));
    std::printf("[ring_kv_i8] max rel L2 vs full cache = %.6g\n", max_l2);
    CHECK(max_l2 < 0.02);

    (void)hipFree(d_cos);
    (void)hipFree(d_sin);
    (void)hipFree(d_q);
    (void)hipFree(d_kn);
    (void)hipFree(d_vn);
    (void)hipFree(d_yf);
    (void)hipFree(d_yr);
    (void)hipStreamDestroy(stream);
    std::printf("[PASS] KvCache INT8 ring-capacity hybrid SWA append + attention parity\n");
    return 0;
}

int test_kv_smoke(const OpsetRegistry& opset, const KernelRegistry& kernels) {
    constexpr uint32_t HKV = 2, D = 128, HQ = 16, KV_CAP = 512;
    KvCacheConfig cfg;
    cfg.num_layers = 2;
    cfg.max_seq_len = KV_CAP;
    cfg.num_kv_heads = HKV;
    cfg.head_dim = D;
    cfg.dtype = DType::BF16;
    cfg.max_batch_tokens = 16;

    KvCache cache;
    CHECK(KvCache::create(cfg, cache).is_ok());
    CHECK(cache.layer_k(0) != cache.layer_v(0));
    CHECK(cache.layer_v(0) != cache.layer_k(1));
    CHECK(cache.memory_bytes() > 0);

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));

    // Verify negative pos_id=-1 padding is a safe no-op.
    const size_t kv_new_bytes = 4u * HKV * D * 2u;
    const size_t row_bytes = HKV * D * 2u;
    CHECK(hip_ok(hipMemsetAsync(cache.layer_k(0), 0x5A, KV_CAP * row_bytes, stream), "clear k"));
    CHECK(hip_ok(hipMemsetAsync(cache.layer_v(0), 0x5A, KV_CAP * row_bytes, stream), "clear v"));
    void *d_kn = nullptr, *d_vn = nullptr;
    CHECK(hip_ok(hipMalloc(&d_kn, kv_new_bytes), "d_kn"));
    CHECK(hip_ok(hipMalloc(&d_vn, kv_new_bytes), "d_vn"));
    CHECK(hip_ok(hipMemsetAsync(d_kn, 0x3C, kv_new_bytes, stream), "fill kn"));
    CHECK(hip_ok(hipMemsetAsync(d_vn, 0x3D, kv_new_bytes, stream), "fill vn"));

    const int32_t host_pos[4] = {0, 1, -1, 2};
    CHECK(cache.prepare_explicit(host_pos, 4, 3, stream).is_ok());

    Graph ga;
    CHECK(build_kv_append_graph(opset, 4, KV_CAP, HKV, D, DType::BF16, ga).is_ok());
    const std::string g_ir = ga.dump();
    CHECK(g_ir.find("-> () [side_effect]") != std::string::npos);

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable ea;
    CHECK(Executable::compile(ga, opset, kernels, opts, ea).is_ok());
    Bindings ba(ea);
    CHECK(ba.set_input(0, d_kn).is_ok());
    CHECK(ba.set_input(1, d_vn).is_ok());
    CHECK(ba.set_input(2, cache.layer_k(0)).is_ok());
    CHECK(ba.set_input(3, cache.layer_v(0)).is_ok());
    CHECK(ba.set_input(4, cache.pos_ids_ptr()).is_ok());
    CHECK(ba.set_output(0, cache.layer_k(0)).is_ok());
    CHECK(ea.capture(ba, stream).is_ok());
    CHECK(ea.run(ba, stream).is_ok());

    std::vector<uint8_t> h_k(4u * row_bytes);
    CHECK(hip_ok(hipMemcpy(h_k.data(), cache.layer_k(0), h_k.size(), hipMemcpyDeviceToHost), "D2H k"));
    CHECK(h_k[0] == 0x3C && h_k[row_bytes] == 0x3C && h_k[2 * row_bytes] == 0x3C);
    CHECK(h_k[3 * row_bytes] == 0x5A); // Slot 3 untouched because pos_ids[2]==-1 skipped!

    // Verify RAW ordering: kv_append MUST execute strictly before sdpa@v2 even with deeper k_new producer.
    Graph gd;
    CHECK(build_decode_step_graph(opset, KV_CAP, HQ, HKV, D, gd).is_ok());
    Executable ed;
    CHECK(Executable::compile(gd, opset, kernels, opts, ed).is_ok());
    const std::string exec_ir = ed.dump();
    const size_t pos_kva = exec_ir.find("core.kv_append@v2");
    const size_t pos_sdpa = exec_ir.find("core.sdpa@v2");
    CHECK(pos_kva != std::string::npos && pos_sdpa != std::string::npos && pos_kva < pos_sdpa);

    (void)hipFree(d_kn);
    (void)hipFree(d_vn);
    (void)hipStreamDestroy(stream);
    std::printf("[PASS] KvCache smoke, -1 padding mask, and RAW scheduler ordering checks\n");
    return 0;
}

int run_parity_mode(const std::string& dir, const OpsetRegistry& opset, const KernelRegistry& kernels) {
    // Expects:
    //   prefill_k.bin [16, 2, 128], prefill_v.bin [16, 2, 128]
    //   steps_q.bin [6, 16, 128], steps_k.bin [6, 2, 128], steps_v.bin [6, 2, 128]
    // Runs:
    //   1) Prefill 16 tokens via kv_append graph
    //   2) Single captured decode graph replayed at pos = 16, 17, 18, 19
    //   3) Rollback truncate(17) and overwrite pos = 17, 18 using same captured graph
    constexpr int64_t PREFILL = 16, HQ = 16, HKV = 2, D = 128, KV_CAP = 512;
    const size_t q1_bytes = static_cast<size_t>(HQ * D) * 2u;
    const size_t kv1_bytes = static_cast<size_t>(HKV * D) * 2u;

    std::vector<uint8_t> pk, pv, sq, sk, sv;
    CHECK(read_bytes(dir + "/prefill_k.bin", pk));
    CHECK(read_bytes(dir + "/prefill_v.bin", pv));
    CHECK(read_bytes(dir + "/steps_q.bin", sq));
    CHECK(read_bytes(dir + "/steps_k.bin", sk));
    CHECK(read_bytes(dir + "/steps_v.bin", sv));

    KvCacheConfig cfg;
    cfg.num_layers = 1;
    cfg.max_seq_len = static_cast<uint32_t>(KV_CAP);
    cfg.num_kv_heads = static_cast<uint32_t>(HKV);
    cfg.head_dim = static_cast<uint32_t>(D);
    cfg.dtype = DType::BF16;
    cfg.max_batch_tokens = 32;
    KvCache cache;
    CHECK(KvCache::create(cfg, cache).is_ok());

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));

    void *d_pk = nullptr, *d_pv = nullptr, *d_q = nullptr, *d_kn = nullptr, *d_vn = nullptr, *d_y = nullptr;
    CHECK(hip_ok(hipMalloc(&d_pk, pk.size()), "d_pk"));
    CHECK(hip_ok(hipMalloc(&d_pv, pv.size()), "d_pv"));
    CHECK(hip_ok(hipMalloc(&d_q, q1_bytes), "d_q"));
    CHECK(hip_ok(hipMalloc(&d_kn, kv1_bytes), "d_kn"));
    CHECK(hip_ok(hipMalloc(&d_vn, kv1_bytes), "d_vn"));
    CHECK(hip_ok(hipMalloc(&d_y, q1_bytes), "d_y"));
    CHECK(hip_ok(hipMemcpy(d_pk, pk.data(), pk.size(), hipMemcpyHostToDevice), "H2D pk"));
    CHECK(hip_ok(hipMemcpy(d_pv, pv.data(), pv.size(), hipMemcpyHostToDevice), "H2D pv"));

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;

    // Step 1: prefill M=16 into KV_CAP=512.
    Graph gp;
    CHECK(build_kv_append_graph(opset, PREFILL, KV_CAP, HKV, D, DType::BF16, gp).is_ok());
    Executable ep;
    CHECK(Executable::compile(gp, opset, kernels, opts, ep).is_ok());
    Bindings bp(ep);
    CHECK(bp.set_input(0, d_pk).is_ok());
    CHECK(bp.set_input(1, d_pv).is_ok());
    CHECK(bp.set_input(2, cache.layer_k(0)).is_ok());
    CHECK(bp.set_input(3, cache.layer_v(0)).is_ok());
    CHECK(bp.set_input(4, cache.pos_ids_ptr()).is_ok());
    CHECK(bp.set_output(0, cache.layer_k(0)).is_ok());
    CHECK(cache.prepare_step(0, static_cast<int32_t>(PREFILL), static_cast<int32_t>(PREFILL), stream).is_ok());
    CHECK(ep.capture(bp, stream).is_ok());
    CHECK(ep.run(bp, stream).is_ok());

    // Step 2: compile and capture ONE combined kv_append -> sdpa@v2 decode graph.
    Graph gd;
    CHECK(build_decode_step_graph(opset, KV_CAP, HQ, HKV, D, gd).is_ok());
    Executable ed;
    CHECK(Executable::compile(gd, opset, kernels, opts, ed).is_ok());
    Bindings bd(ed);
    CHECK(bd.set_input(0, d_q).is_ok());
    CHECK(bd.set_input(1, d_kn).is_ok());
    CHECK(bd.set_input(2, d_vn).is_ok());
    CHECK(bd.set_input(3, cache.layer_k(0)).is_ok());
    CHECK(bd.set_input(4, cache.layer_v(0)).is_ok());
    CHECK(bd.set_input(5, cache.pos_ids_ptr()).is_ok());
    CHECK(bd.set_input(6, cache.seq_len_ptr()).is_ok());
    CHECK(bd.set_output(0, d_y).is_ok());
    CHECK(ed.capture(bd, stream).is_ok());

    std::vector<uint8_t> out(q1_bytes);
    auto run_step = [&](int step_idx, int32_t pos, const char* fname) {
        CHECK(hip_ok(hipMemcpyAsync(d_q, sq.data() + step_idx * q1_bytes, q1_bytes, hipMemcpyHostToDevice, stream), "H2D q"));
        CHECK(hip_ok(hipMemcpyAsync(d_kn, sk.data() + step_idx * kv1_bytes, kv1_bytes, hipMemcpyHostToDevice, stream), "H2D kn"));
        CHECK(hip_ok(hipMemcpyAsync(d_vn, sv.data() + step_idx * kv1_bytes, kv1_bytes, hipMemcpyHostToDevice, stream), "H2D vn"));
        CHECK(cache.prepare_step(pos, 1, 1, stream).is_ok());
        CHECK(ed.run(bd, stream).is_ok());
        CHECK(hip_ok(hipMemcpy(out.data(), d_y, q1_bytes, hipMemcpyDeviceToHost), "D2H y"));
        CHECK(write_bytes(dir + "/" + fname, out.data(), out.size()));
    };

    // Normal decode: positions 16, 17, 18, 19.
    run_step(0, 16, "out_0.bin");
    run_step(1, 17, "out_1.bin");
    run_step(2, 18, "out_2.bin");
    run_step(3, 19, "out_3.bin");
    CHECK(ed.hip_graph_replay_count() == 4);

    // Speculative rollback to 17, then replay steps 4 and 5 at positions 17 and 18.
    CHECK(cache.truncate(17, stream).is_ok());
    CHECK(cache.cursor() == 17);
    run_step(4, 17, "out_4.bin");
    run_step(5, 18, "out_5.bin");
    CHECK(ed.hip_graph_replay_count() == 6);

    (void)hipFree(d_pk);
    (void)hipFree(d_pv);
    (void)hipFree(d_q);
    (void)hipFree(d_kn);
    (void)hipFree(d_vn);
    (void)hipFree(d_y);
    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}

} // namespace

int main(int argc, char** argv) {
    if (test_page_pool() != 0) return 1;

    const int dev = select_gfx1201_device();
    if (dev < 0) {
        std::fprintf(stderr, "No gfx1201 HIP device found\n");
        return 1;
    }
    if (!hip_ok(hipSetDevice(dev), "hipSetDevice")) return 1;

    OpsetRegistry opset;
    if (Status st = register_core_opset_v1(opset); !st) return 1;
    if (Status st = register_core_opset_v2(opset); !st) return 1;

    KernelRegistry kernels;
    if (Status st = register_flydsl_kernels_gfx1201(opset, kernels); !st) return 1;
    kernels.init_modules();

    if (argc >= 3 && std::string(argv[1]) == "--parity-dir") {
        return run_parity_mode(argv[2], opset, kernels);
    }
    if (test_kv_smoke(opset, kernels) != 0) return 1;
    if (test_ring_kv_parity(opset, kernels) != 0) return 1;
    if (test_ring_kv_i8_parity(opset, kernels) != 0) return 1;
    TEST_MAIN_END();
}
