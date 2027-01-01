#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "flydsl_loom_decode_combine_bf16.h"
#include "flydsl_loom_decode_splitk_bf16.h"
#include "flydsl_loom_decode_splitk_g4_bf16.h"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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

Status build_decode_graph(const OpsetRegistry& opset,
                          int64_t kv_cap,
                          int64_t hq,
                          int64_t hkv,
                          int64_t d,
                          bool with_seq_len,
                          Graph& out_graph) {
    GraphBuilder gb(opset, "core", with_seq_len ? 2 : 1);
    uint32_t q = 0, k = 0, v = 0, seq = kInvalidId;
    if (Status st = gb.add_input("q", TensorDesc::make_dense(DType::BF16, {1, hq, d}), q); !st) return st;
    if (Status st = gb.add_input("k", TensorDesc::make_dense(DType::BF16, {kv_cap, hkv, d}), k); !st) return st;
    if (Status st = gb.add_input("v", TensorDesc::make_dense(DType::BF16, {kv_cap, hkv, d}), v); !st) return st;
    std::vector<uint32_t> ins = {q, k, v};
    if (with_seq_len) {
        if (Status st = gb.add_input("seq_len", TensorDesc::make_dense(DType::INT32, {1}), seq); !st) return st;
        ins = {q, k, v, seq};
    }
    AttrMap attrs;
    attrs.set("causal", true);
    attrs.set("scale", 0.0);
    std::vector<uint32_t> outs;
    if (Status st = gb.add_node("core", "sdpa", ins, 1, attrs, {}, outs); !st) return st;
    if (Status st = gb.mark_output(outs[0], "y"); !st) return st;
    return gb.finalize(out_graph);
}

int run_parity_mode(const std::string& dir, const OpsetRegistry& opset, const KernelRegistry& kernels) {
    // meta.txt lines: <tag> <kv_cap> <hq> <hkv> <d> <has_seq_len> <seq_len_val>
    std::ifstream meta(dir + "/meta.txt");
    if (!meta) {
        std::fprintf(stderr, "Failed to open %s/meta.txt\n", dir.c_str());
        return 1;
    }

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));

    std::string tag;
    int64_t kv_cap = 0, hq = 0, hkv = 0, d = 0;
    int has_seq = 0, seq_val = 0;
    while (meta >> tag >> kv_cap >> hq >> hkv >> d >> has_seq >> seq_val) {
        const std::string prefix = dir + "/" + tag;
        std::vector<uint8_t> hq_b, hk_b, hv_b;
        CHECK(read_bytes(prefix + "_q.bin", hq_b));
        CHECK(read_bytes(prefix + "_k.bin", hk_b));
        CHECK(read_bytes(prefix + "_v.bin", hv_b));

        void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_y = nullptr;
        int32_t* d_seq = nullptr;
        CHECK(hip_ok(hipMalloc(&d_q, hq_b.size()), "d_q"));
        CHECK(hip_ok(hipMalloc(&d_k, hk_b.size()), "d_k"));
        CHECK(hip_ok(hipMalloc(&d_v, hv_b.size()), "d_v"));
        CHECK(hip_ok(hipMalloc(&d_y, hq_b.size()), "d_y"));
        CHECK(hip_ok(hipMemcpy(d_q, hq_b.data(), hq_b.size(), hipMemcpyHostToDevice), "H2D q"));
        CHECK(hip_ok(hipMemcpy(d_k, hk_b.data(), hk_b.size(), hipMemcpyHostToDevice), "H2D k"));
        CHECK(hip_ok(hipMemcpy(d_v, hv_b.data(), hv_b.size(), hipMemcpyHostToDevice), "H2D v"));

        Graph g;
        CHECK(build_decode_graph(opset, kv_cap, hq, hkv, d, has_seq != 0, g).is_ok());

        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = "gfx1201";
        opts.enable_hip_graph = true;
        Executable exec;
        CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        const std::string ir = exec.dump();
        CHECK(ir.find("flydsl_loom_decode_bf16") != std::string::npos);

        Bindings b(exec);
        CHECK(b.set_input(0, d_q).is_ok());
        CHECK(b.set_input(1, d_k).is_ok());
        CHECK(b.set_input(2, d_v).is_ok());
        if (has_seq != 0) {
            CHECK(hip_ok(hipMalloc(&d_seq, sizeof(int32_t)), "d_seq"));
            int32_t v0 = static_cast<int32_t>(seq_val);
            CHECK(hip_ok(hipMemcpy(d_seq, &v0, sizeof(int32_t), hipMemcpyHostToDevice), "H2D seq"));
            CHECK(b.set_input(3, d_seq).is_ok());
        }
        CHECK(b.set_output(0, d_y).is_ok());

        CHECK(exec.capture(b, stream).is_ok());
        CHECK(exec.run(b, stream).is_ok());
        std::vector<uint8_t> out(hq_b.size());
        CHECK(hip_ok(hipMemcpy(out.data(), d_y, out.size(), hipMemcpyDeviceToHost), "D2H y"));
        CHECK(write_bytes(prefix + "_out.bin", out.data(), out.size()));

        // If cursor test includes secondary sequence lengths in seq2.txt, mutate IN-PLACE and replay!
        if (has_seq != 0) {
            std::ifstream s2(prefix + "_seq2.txt");
            int seq_next = 0;
            int idx = 2;
            while (s2 >> seq_next) {
                int32_t vn = static_cast<int32_t>(seq_next);
                CHECK(hip_ok(hipMemcpy(d_seq, &vn, sizeof(int32_t), hipMemcpyHostToDevice), "H2D seq_next"));
                CHECK(exec.run(b, stream).is_ok());
                CHECK(hip_ok(hipMemcpy(out.data(), d_y, out.size(), hipMemcpyDeviceToHost), "D2H y next"));
                CHECK(write_bytes(prefix + "_out" + std::to_string(idx) + ".bin", out.data(), out.size()));
                ++idx;
            }
        }

        if (d_seq) (void)hipFree(d_seq);
        (void)hipFree(d_q);
        (void)hipFree(d_k);
        (void)hipFree(d_v);
        (void)hipFree(d_y);
    }

    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}

int run_bench_mode(const OpsetRegistry& opset, const KernelRegistry& kernels, bool flush_mall, bool ring_cold, bool g4_mode) {
    const int64_t HQ = g4_mode ? 8 : 16, HKV = 2, D = 128;
    const int64_t kv_list[] = {128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    const size_t flush_bytes = (flush_mall && !ring_cold) ? (128u * 1024u * 1024u) : 0u;
    void* d_flush = nullptr;
    if (flush_bytes > 0) CHECK(hip_ok(hipMalloc(&d_flush, flush_bytes), "d_flush"));

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));
    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    CHECK(hip_ok(hipEventCreate(&ev_s), "ev_s"));
    CHECK(hip_ok(hipEventCreate(&ev_e), "ev_e"));

    std::printf("\n=== Loom Decode Bench (bf16, HQ=%lld, HKV=%lld, D=128, flush_mall=%d, ring_cold=%d) ===\n",
                static_cast<long long>(HQ), static_cast<long long>(HKV), flush_mall ? 1 : 0, ring_cold ? 1 : 0);
    std::printf("  %-8s  %10s  %10s  %10s  %10s\n", "KV_LEN", "med_us", "p10_us", "GB/s", "variant");

    for (int64_t kv : kv_list) {
        const size_t q_bytes = static_cast<size_t>(HQ * D) * 2u;
        const size_t kv_bytes = static_cast<size_t>(kv * HKV * D) * 2u;
        auto alloc_rand = [](size_t bytes, uint32_t seed) -> void* {
            void* p = nullptr;
            CHECK(hip_ok(hipMalloc(&p, bytes), "hipMalloc bench"));
            const size_t n16 = (bytes + 1) / 2;
            std::vector<uint16_t> h(n16);
            uint32_t s = seed;
            for (size_t i = 0; i < n16; ++i) {
                s = s * 1664525u + 1013904223u;
                h[i] = static_cast<uint16_t>(((s >> 31) << 15) | ((0x7Au + ((s >> 24) & 3u)) << 7) | ((s >> 16) & 0x7Fu));
            }
            CHECK(hip_ok(hipMemcpy(p, h.data(), bytes, hipMemcpyHostToDevice), "H2D rand"));
            return p;
        };

        const size_t one_kv_pair = 2u * kv_bytes;
        const int ring_n = ring_cold
                               ? static_cast<int>(std::clamp<size_t>((256u * 1024u * 1024u + one_kv_pair - 1u) / one_kv_pair, 4u, 256u))
                               : 1;
        void* d_q = alloc_rand(q_bytes, 1u);
        std::vector<void*> d_ks(static_cast<size_t>(ring_n), nullptr);
        std::vector<void*> d_vs(static_cast<size_t>(ring_n), nullptr);
        // Allocate one source buffer and copy for fast setup when ring_n is large.
        d_ks[0] = alloc_rand(kv_bytes, 2u);
        d_vs[0] = alloc_rand(kv_bytes, 3u);
        for (int ri = 1; ri < ring_n; ++ri) {
            CHECK(hip_ok(hipMalloc(&d_ks[static_cast<size_t>(ri)], kv_bytes), "ring k"));
            CHECK(hip_ok(hipMalloc(&d_vs[static_cast<size_t>(ri)], kv_bytes), "ring v"));
            CHECK(hip_ok(hipMemcpy(d_ks[static_cast<size_t>(ri)], d_ks[0], kv_bytes, hipMemcpyDeviceToDevice), "ring kc"));
            CHECK(hip_ok(hipMemcpy(d_vs[static_cast<size_t>(ri)], d_vs[0], kv_bytes, hipMemcpyDeviceToDevice), "ring vc"));
        }
        void* d_y = nullptr;
        CHECK(hip_ok(hipMalloc(&d_y, q_bytes), "d_y"));

        const int batch = (kv <= 1024) ? 50 : (kv <= 8192 ? 20 : 10);
        const int reps = ring_cold ? std::max(32, ring_n * 2) : 30;
        const int eff_batch = (flush_mall || ring_cold) ? 1 : batch;

        auto bench_backend = [&](const char* label, Backend pref, const char* override_variant) {
            Graph g;
            CHECK(build_decode_graph(opset, kv, HQ, HKV, D, false, g).is_ok());

            KernelRegistry local_kr;
            CHECK(register_flydsl_kernels_gfx1201(opset, local_kr).is_ok());
            local_kr.init_modules();
            if (override_variant) {
                DispatchTable dt;
                DispatchOverrideKey key;
                key.op_qualified_name = "core.sdpa@v1";
                key.dtypes_key = "bf16,bf16,bf16->bf16";
                key.shape_key = "*";
                key.attrs_key = "*";
                dt.set_winner(key, override_variant);
                local_kr.set_dispatch_table(std::move(dt));
            }

            CompileOptions opts;
            opts.device = DeviceType::Hip;
            opts.target_arch = "gfx1201";
            opts.preferred_backend = pref;
            opts.enable_hip_graph = true;
            Executable exec;
            CHECK(Executable::compile(g, opset, local_kr, opts, exec).is_ok());

            std::vector<hipGraph_t> hgs(static_cast<size_t>(ring_n), nullptr);
            std::vector<hipGraphExec_t> hges(static_cast<size_t>(ring_n), nullptr);
            for (int ri = 0; ri < ring_n; ++ri) {
                Bindings b(exec);
                CHECK(b.set_input(0, d_q).is_ok());
                CHECK(b.set_input(1, d_ks[static_cast<size_t>(ri)]).is_ok());
                CHECK(b.set_input(2, d_vs[static_cast<size_t>(ri)]).is_ok());
                CHECK(b.set_output(0, d_y).is_ok());
                CHECK(hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin cap"));
                for (int i = 0; i < eff_batch; ++i) {
                    CHECK(exec.run(b, stream).is_ok());
                }
                CHECK(hip_ok(hipStreamEndCapture(stream, &hgs[static_cast<size_t>(ri)]), "end cap"));
                CHECK(hip_ok(hipGraphInstantiate(&hges[static_cast<size_t>(ri)], hgs[static_cast<size_t>(ri)], nullptr, nullptr, 0), "inst"));
            }
            for (int w = 0; w < std::max(5, ring_n); ++w) {
                CHECK(hip_ok(hipGraphLaunch(hges[static_cast<size_t>(w % ring_n)], stream), "warmup"));
            }
            CHECK(hip_ok(hipStreamSynchronize(stream), "warmup sync"));

            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            for (int r = 0; r < reps; ++r) {
                if (d_flush) {
                    CHECK(hip_ok(hipMemsetAsync(d_flush, r & 0xFF, flush_bytes, stream), "flush"));
                    CHECK(hip_ok(hipStreamSynchronize(stream), "flush sync"));
                }
                CHECK(hip_ok(hipEventRecord(ev_s, stream), "ev_s"));
                CHECK(hip_ok(hipGraphLaunch(hges[static_cast<size_t>(r % ring_n)], stream), "launch"));
                CHECK(hip_ok(hipEventRecord(ev_e, stream), "ev_e"));
                CHECK(hip_ok(hipEventSynchronize(ev_e), "sync"));
                float ms = 0.0f;
                CHECK(hip_ok(hipEventElapsedTime(&ms, ev_s, ev_e), "elapsed"));
                samples.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(eff_batch));
            }
            std::sort(samples.begin(), samples.end());
            const double med = samples[samples.size() / 2];
            const double p10 = samples[samples.size() / 10];
            const double total_bytes = static_cast<double>(2 * kv_bytes + 2 * q_bytes);
            const double gb_s = med > 0.0 ? ((total_bytes / 1e9) / (med / 1e6)) : 0.0;
            std::printf("  %-8lld  %10.2f  %10.2f  %10.1f  %s\n",
                        static_cast<long long>(kv), med, p10, gb_s, label);

            for (int ri = 0; ri < ring_n; ++ri) {
                (void)hipGraphExecDestroy(hges[static_cast<size_t>(ri)]);
                (void)hipGraphDestroy(hgs[static_cast<size_t>(ri)]);
            }
        };

        bench_backend("loom_decode", Backend::FlyDsl, "flydsl_loom_decode_bf16");
        if (!ring_cold && !g4_mode) {
            bench_backend("sdpa_gqa128", Backend::FlyDsl, "flydsl_sdpa_bf16_gqa128");
        }
        (void)hipFree(d_q);
        for (int ri = 0; ri < ring_n; ++ri) {
            (void)hipFree(d_ks[static_cast<size_t>(ri)]);
            (void)hipFree(d_vs[static_cast<size_t>(ri)]);
        }
        (void)hipFree(d_y);
    }

    (void)hipEventDestroy(ev_s);
    (void)hipEventDestroy(ev_e);
    (void)hipStreamDestroy(stream);
    if (d_flush) (void)hipFree(d_flush);
    TEST_MAIN_END();
}

uint16_t f32_to_bf16_trunc(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_local(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void test_sdpa_kv_gqa4(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    constexpr int64_t KV_CAP = 256, HQ = 8, HKV = 2, D = 128;
    const int32_t seq0 = 37;
    std::vector<uint16_t> hq(static_cast<size_t>(HQ * D));
    std::vector<uint16_t> hk(static_cast<size_t>(KV_CAP * HKV * D), 0);
    std::vector<uint16_t> hv(static_cast<size_t>(KV_CAP * HKV * D), 0);
    uint32_t s = 12345u;
    auto rnd = [&]() -> float {
        s = s * 1664525u + 1013904223u;
        return (static_cast<int32_t>(s >> 8) / static_cast<float>(1 << 23)) * 0.5f;
    };
    for (auto& x : hq) x = f32_to_bf16_trunc(rnd());
    for (int64_t t = 0; t < KV_CAP; ++t) {
        for (int64_t j = 0; j < HKV * D; ++j) {
            hk[static_cast<size_t>(t * HKV * D + j)] = f32_to_bf16_trunc(rnd());
            hv[static_cast<size_t>(t * HKV * D + j)] = f32_to_bf16_trunc(rnd());
        }
    }
    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_y = nullptr;
    int32_t* d_seq = nullptr;
    CHECK(hip_ok(hipMalloc(&d_q, hq.size() * 2), "g4 q"));
    CHECK(hip_ok(hipMalloc(&d_k, hk.size() * 2), "g4 k"));
    CHECK(hip_ok(hipMalloc(&d_v, hv.size() * 2), "g4 v"));
    CHECK(hip_ok(hipMalloc(&d_y, hq.size() * 2), "g4 y"));
    CHECK(hip_ok(hipMalloc(&d_seq, sizeof(int32_t)), "g4 seq"));
    CHECK(hip_ok(hipMemcpy(d_q, hq.data(), hq.size() * 2, hipMemcpyHostToDevice), "g4 H2D q"));
    CHECK(hip_ok(hipMemcpy(d_k, hk.data(), hk.size() * 2, hipMemcpyHostToDevice), "g4 H2D k"));
    CHECK(hip_ok(hipMemcpy(d_v, hv.data(), hv.size() * 2, hipMemcpyHostToDevice), "g4 H2D v"));

    GraphBuilder gb(opset, "core", 2);
    uint32_t iq = 0, ik = 0, iv = 0, is = 0;
    CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {1, HQ, D}), iq).is_ok());
    CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {KV_CAP, HKV, D}), ik).is_ok());
    CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {KV_CAP, HKV, D}), iv).is_ok());
    CHECK(gb.add_input("seq_len", TensorDesc::make_dense(DType::INT32, {1}), is).is_ok());
    AttrMap attrs;
    attrs.set("causal", true);
    attrs.set("scale", 0.0);
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "sdpa_kv", {iq, ik, iv, is}, 1, attrs, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    const std::string ir = exec.dump();
    CHECK(ir.find("flydsl_loom_decode_kv_bf16") != std::string::npos);
    Bindings b(exec);
    CHECK(b.set_input(0, d_q).is_ok());
    CHECK(b.set_input(1, d_k).is_ok());
    CHECK(b.set_input(2, d_v).is_ok());
    CHECK(b.set_input(3, d_seq).is_ok());
    CHECK(b.set_output(0, d_y).is_ok());
    CHECK(exec.capture(b, stream).is_ok());

    for (int32_t seq : {1, 12, 15, 16, 17, 31, 32, 33, seq0, 63, 64, 65, 127, 128, 129, 255, 256}) {
        CHECK(hip_ok(hipMemcpy(d_seq, &seq, sizeof(int32_t), hipMemcpyHostToDevice), "g4 H2D seq"));
        CHECK(exec.run(b, stream).is_ok());
        std::vector<uint16_t> hy(hq.size());
        CHECK(hip_ok(hipMemcpy(hy.data(), d_y, hy.size() * 2, hipMemcpyDeviceToHost), "g4 D2H y"));
        std::vector<float> ref(hq.size(), 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (int64_t h = 0; h < HQ; ++h) {
            const int64_t hkv = h / (HQ / HKV);
            std::vector<float> sc(static_cast<size_t>(seq));
            float mx = -1e30f;
            for (int32_t t = 0; t < seq; ++t) {
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    dot += bf16_to_f32_local(hq[static_cast<size_t>(h * D + d)]) *
                           bf16_to_f32_local(hk[static_cast<size_t>((t * HKV + hkv) * D + d)]);
                }
                sc[static_cast<size_t>(t)] = dot * scale;
                mx = std::max(mx, sc[static_cast<size_t>(t)]);
            }
            float sum = 0.0f;
            for (int32_t t = 0; t < seq; ++t) {
                sc[static_cast<size_t>(t)] = std::exp(sc[static_cast<size_t>(t)] - mx);
                sum += sc[static_cast<size_t>(t)];
            }
            for (int64_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int32_t t = 0; t < seq; ++t) {
                    acc += (sc[static_cast<size_t>(t)] / sum) *
                           bf16_to_f32_local(hv[static_cast<size_t>((t * HKV + hkv) * D + d)]);
                }
                ref[static_cast<size_t>(h * D + d)] = acc;
            }
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = bf16_to_f32_local(hy[i]) - ref[i];
            num += d * d;
            den += ref[i] * ref[i];
        }
        const double rel = std::sqrt(num / (den + 1e-12));
        std::printf("[PASS] sdpa_kv GQA4 seq=%d relL2=%.5f\n", seq, rel);
        CHECK(rel < 0.02);
    }

    (void)hipFree(d_seq);
    (void)hipFree(d_q);
    (void)hipFree(d_k);
    (void)hipFree(d_v);
    (void)hipFree(d_y);
}

void test_sdpa_kv_ring_sliding_muse(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    constexpr int64_t KV_CAP = 3072, HQ = 32, HKV = 2, D = 128;
    constexpr int32_t SLIDING_W = 2048;
    std::vector<uint16_t> hq(static_cast<size_t>(HQ * D));
    std::vector<uint16_t> hk(static_cast<size_t>(KV_CAP * HKV * D));
    std::vector<uint16_t> hv(static_cast<size_t>(KV_CAP * HKV * D));
    uint32_t s = 98765u;
    auto rnd = [&]() -> float {
        s = s * 1664525u + 1013904223u;
        return (static_cast<int32_t>(s >> 8) / static_cast<float>(1 << 23)) * 0.5f;
    };
    for (auto& x : hq) x = f32_to_bf16_trunc(rnd());
    for (auto& x : hk) x = f32_to_bf16_trunc(rnd());
    for (auto& x : hv) x = f32_to_bf16_trunc(rnd());

    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_y = nullptr;
    int32_t* d_seq = nullptr;
    CHECK(hip_ok(hipMalloc(&d_q, hq.size() * 2), "ring q"));
    CHECK(hip_ok(hipMalloc(&d_k, hk.size() * 2), "ring k"));
    CHECK(hip_ok(hipMalloc(&d_v, hv.size() * 2), "ring v"));
    CHECK(hip_ok(hipMalloc(&d_y, hq.size() * 2), "ring y"));
    CHECK(hip_ok(hipMalloc(&d_seq, sizeof(int32_t)), "ring seq"));
    CHECK(hip_ok(hipMemcpy(d_q, hq.data(), hq.size() * 2, hipMemcpyHostToDevice), "ring H2D q"));
    CHECK(hip_ok(hipMemcpy(d_k, hk.data(), hk.size() * 2, hipMemcpyHostToDevice), "ring H2D k"));
    CHECK(hip_ok(hipMemcpy(d_v, hv.data(), hv.size() * 2, hipMemcpyHostToDevice), "ring H2D v"));

    GraphBuilder gb(opset, "core", 2);
    uint32_t iq = 0, ik = 0, iv = 0, is = 0;
    CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {1, HQ, D}), iq).is_ok());
    CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {KV_CAP, HKV, D}), ik).is_ok());
    CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {KV_CAP, HKV, D}), iv).is_ok());
    CHECK(gb.add_input("seq_len", TensorDesc::make_dense(DType::INT32, {1}), is).is_ok());
    AttrMap attrs;
    attrs.set("causal", true);
    attrs.set("scale", 0.0);
    attrs.set("sliding_window", static_cast<int64_t>(SLIDING_W));
    attrs.set("ring", true);
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "sdpa_kv", {iq, ik, iv, is}, 1, attrs, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    const std::string ir = exec.dump();
    CHECK(ir.find("flydsl_loom_decode_kv_bf16") != std::string::npos);

    Bindings b(exec);
    CHECK(b.set_input(0, d_q).is_ok());
    CHECK(b.set_input(1, d_k).is_ok());
    CHECK(b.set_input(2, d_v).is_ok());
    CHECK(b.set_input(3, d_seq).is_ok());
    CHECK(b.set_output(0, d_y).is_ok());
    CHECK(exec.capture(b, stream).is_ok());

    for (int32_t seq : {1, 17, 157, 2048, 2049, 2500, 3072, 3100}) {
        CHECK(hip_ok(hipMemcpy(d_seq, &seq, sizeof(int32_t), hipMemcpyHostToDevice), "ring H2D seq"));
        CHECK(exec.run(b, stream).is_ok());
        std::vector<uint16_t> hy(hq.size());
        CHECK(hip_ok(hipMemcpy(hy.data(), d_y, hy.size() * 2, hipMemcpyDeviceToHost), "ring D2H y"));
        std::vector<float> ref(hq.size(), 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int32_t lo = std::max<int32_t>(0, seq - SLIDING_W);
        for (int64_t h = 0; h < HQ; ++h) {
            const int64_t hkv = h / (HQ / HKV);
            std::vector<float> sc(static_cast<size_t>(seq - lo));
            float mx = -1e30f;
            for (int32_t t = lo; t < seq; ++t) {
                const int64_t slot = static_cast<int64_t>(t) % KV_CAP;
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    dot += bf16_to_f32_local(hq[static_cast<size_t>(h * D + d)]) *
                           bf16_to_f32_local(hk[static_cast<size_t>((slot * HKV + hkv) * D + d)]);
                }
                sc[static_cast<size_t>(t - lo)] = dot * scale;
                mx = std::max(mx, sc[static_cast<size_t>(t - lo)]);
            }
            float sum = 0.0f;
            for (auto& v : sc) {
                v = std::exp(v - mx);
                sum += v;
            }
            for (int64_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int32_t t = lo; t < seq; ++t) {
                    const int64_t slot = static_cast<int64_t>(t) % KV_CAP;
                    acc += (sc[static_cast<size_t>(t - lo)] / sum) *
                           bf16_to_f32_local(hv[static_cast<size_t>((slot * HKV + hkv) * D + d)]);
                }
                ref[static_cast<size_t>(h * D + d)] = acc;
            }
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = bf16_to_f32_local(hy[i]) - ref[i];
            num += d * d;
            den += ref[i] * ref[i];
        }
        const double rel = std::sqrt(num / (den + 1e-12));
        std::printf("[PASS] sdpa_kv ring/sliding seq=%d relL2=%.5f\n", seq, rel);
        CHECK(rel < 0.02);
    }

    (void)hipFree(d_seq);
    (void)hipFree(d_q);
    (void)hipFree(d_k);
    (void)hipFree(d_v);
    (void)hipFree(d_y);
}

} // namespace

int run_split_sweep(bool g4_mode) {
    const int64_t HQ = g4_mode ? 8 : 16, HKV = 2, D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int32_t splits_list[] = {8, 16, 32, 64, 96, 128};
    const int64_t kv_list[] = {4096, 8192, 16384, 32768, 65536};
    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "stream"));
    hipEvent_t e0 = nullptr, e1 = nullptr;
    CHECK(hip_ok(hipEventCreate(&e0), "e0"));
    CHECK(hip_ok(hipEventCreate(&e1), "e1"));

    const size_t q_bytes = static_cast<size_t>(HQ * D) * 2u;
    void *d_q = nullptr, *d_y = nullptr, *d_pa = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    int32_t* d_seq = nullptr;
    CHECK(hip_ok(hipMalloc(&d_q, q_bytes), "q"));
    CHECK(hip_ok(hipMalloc(&d_y, q_bytes), "y"));
    CHECK(hip_ok(hipMalloc(&d_pa, 128u * HQ * 128u * 4u), "pa"));
    CHECK(hip_ok(hipMalloc(&d_pm, 128u * HQ * 4u), "pm"));
    CHECK(hip_ok(hipMalloc(&d_pl, 128u * HQ * 4u), "pl"));
    CHECK(hip_ok(hipMalloc(&d_seq, 4u), "seq"));
    CHECK(hip_ok(hipMemset(d_q, 0x3C, q_bytes), "mq"));

    auto call_s1 = [&](void* dk, void* dv, int32_t kv, int32_t ns) {
        if (g4_mode) {
            return loom_aot_flydsl_loom_decode_splitk_g4_bf16_gfx1201_call(
                d_q, dk, dv, d_y, d_pa, d_pm, d_pl, d_seq, kv, static_cast<int32_t>(HQ), static_cast<int32_t>(HKV), scale, ns, 0, 0, 0, stream);
        }
        return loom_aot_flydsl_loom_decode_splitk_bf16_gfx1201_call(
            d_q, dk, dv, d_y, d_pa, d_pm, d_pl, d_seq, kv, static_cast<int32_t>(HQ), static_cast<int32_t>(HKV), scale, ns, 0, 0, 0, stream);
    };

    std::printf("\n=== Split Sweep (bf16, HQ=%lld, HKV=%lld, D=128, ring_cold stage1-only & combine-only) ===\n",
                static_cast<long long>(HQ), static_cast<long long>(HKV));
    for (int64_t kv : kv_list) {
        const size_t kv_bytes = static_cast<size_t>(kv * HKV * D) * 2u;
        const int ring_n = static_cast<int>(std::clamp<size_t>((256u * 1024u * 1024u + 2u * kv_bytes - 1u) / (2u * kv_bytes), 4u, 64u));
        std::vector<void*> ks(static_cast<size_t>(ring_n)), vs(static_cast<size_t>(ring_n));
        for (int i = 0; i < ring_n; ++i) {
            CHECK(hip_ok(hipMalloc(&ks[static_cast<size_t>(i)], kv_bytes), "rk"));
            CHECK(hip_ok(hipMalloc(&vs[static_cast<size_t>(i)], kv_bytes), "rv"));
            CHECK(hip_ok(hipMemset(ks[static_cast<size_t>(i)], 0x3C, kv_bytes), "mk"));
            CHECK(hip_ok(hipMemset(vs[static_cast<size_t>(i)], 0x3C, kv_bytes), "mv"));
        }
        CHECK(hip_ok(hipDeviceSynchronize(), "init sync"));
        std::printf("KV=%-6lld (%.2f MB, ring=%d):\n", static_cast<long long>(kv), (2.0 * kv_bytes) / 1e6, ring_n);
        for (int32_t ns : splits_list) {
            const int reps = std::max(40, ring_n * 2);
            // Time batched 20 launches cycling ring buffers inside one HIP Graph (no host launch overhead).
            hipGraph_t g1 = nullptr, gc = nullptr;
            hipGraphExec_t ge1 = nullptr, gec = nullptr;
            CHECK(hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "c1"));
            for (int r = 0; r < ring_n; ++r) {
                CHECK(call_s1(ks[static_cast<size_t>(r)], vs[static_cast<size_t>(r)], static_cast<int32_t>(kv), ns) == 0);
            }
            CHECK(hip_ok(hipStreamEndCapture(stream, &g1), "e1"));
            CHECK(hip_ok(hipGraphInstantiate(&ge1, g1, nullptr, nullptr, 0), "i1"));
            CHECK(hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "cc"));
            for (int r = 0; r < 20; ++r) {
                CHECK(loom_aot_flydsl_loom_decode_combine_bf16_gfx1201_call(
                    d_pa, d_pm, d_pl, d_y, static_cast<int32_t>(HQ), ns, stream) == 0);
            }
            CHECK(hip_ok(hipStreamEndCapture(stream, &gc), "ec"));
            CHECK(hip_ok(hipGraphInstantiate(&gec, gc, nullptr, nullptr, 0), "ic"));
            (void)reps;
            for (int w = 0; w < 3; ++w) {
                CHECK(hip_ok(hipGraphLaunch(ge1, stream), "w1"));
                CHECK(hip_ok(hipGraphLaunch(gec, stream), "wc"));
            }
            CHECK(hip_ok(hipStreamSynchronize(stream), "ws"));
            std::vector<double> s1_v, sc_v;
            for (int it = 0; it < 15; ++it) {
                float ms = 0.0f;
                CHECK(hip_ok(hipEventRecord(e0, stream), "r0"));
                CHECK(hip_ok(hipGraphLaunch(ge1, stream), "l1"));
                CHECK(hip_ok(hipEventRecord(e1, stream), "r1"));
                CHECK(hip_ok(hipEventSynchronize(e1), "s1"));
                CHECK(hip_ok(hipEventElapsedTime(&ms, e0, e1), "t1"));
                s1_v.push_back(ms * 1000.0 / ring_n);
                CHECK(hip_ok(hipEventRecord(e0, stream), "c0"));
                CHECK(hip_ok(hipGraphLaunch(gec, stream), "lc"));
                CHECK(hip_ok(hipEventRecord(e1, stream), "c1"));
                CHECK(hip_ok(hipEventSynchronize(e1), "sc"));
                CHECK(hip_ok(hipEventElapsedTime(&ms, e0, e1), "tc"));
                sc_v.push_back(ms * 1000.0 / 20.0);
            }
            std::sort(s1_v.begin(), s1_v.end());
            std::sort(sc_v.begin(), sc_v.end());
            const double s1 = s1_v[s1_v.size() / 2];
            const double sc = sc_v[sc_v.size() / 2];
            const double gbs = (2.0 * kv_bytes / 1e9) / (s1 / 1e6);
            std::printf("  splits=%3d  stage1=%7.2f us (%5.1f GB/s)  combine=%5.2f us  sum=%7.2f us\n",
                        ns, s1, gbs, sc, s1 + sc);
            (void)hipGraphExecDestroy(ge1); (void)hipGraphDestroy(g1);
            (void)hipGraphExecDestroy(gec); (void)hipGraphDestroy(gc);
        }
        for (int i = 0; i < ring_n; ++i) { (void)hipFree(ks[static_cast<size_t>(i)]); (void)hipFree(vs[static_cast<size_t>(i)]); }
    }
    (void)hipFree(d_seq); (void)hipFree(d_pl); (void)hipFree(d_pm); (void)hipFree(d_pa); (void)hipFree(d_y); (void)hipFree(d_q);
    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}

int main(int argc, char** argv) {
    const int dev = select_gfx1201_device();
    if (dev < 0) {
        std::fprintf(stderr, "No gfx1201 HIP device found\n");
        return 1;
    }
    if (!hip_ok(hipSetDevice(dev), "hipSetDevice")) return 1;

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    if (argc == 3 && std::string(argv[1]) == "--parity-dir") {
        return run_parity_mode(argv[2], opset, kernels);
    }
    if (argc >= 2 && std::string(argv[1]) == "--split-sweep") {
        const bool g4 = (argc >= 3 && std::string(argv[2]) == "--g4");
        return run_split_sweep(g4);
    }
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        bool flush = false, ring = false, g4 = false;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--flush") flush = true;
            else if (a == "--ring") ring = true;
            else if (a == "--g4") g4 = true;
        }
        return run_bench_mode(opset, kernels, flush, ring, g4);
    }

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));
    test_sdpa_kv_gqa4(opset, kernels, stream);
    test_sdpa_kv_ring_sliding_muse(opset, kernels, stream);
    CHECK(hip_ok(hipStreamDestroy(stream), "hipStreamDestroy"));

    // Smoke test: KV_CAP=4096 with dynamic device seq_len mutated inside captured HIP Graph.
    constexpr int64_t KV_CAP = 4096, HQ = 16, HKV = 2, D = 128;
    Graph g;
    CHECK(build_decode_graph(opset, KV_CAP, HQ, HKV, D, true, g).is_ok());
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    const std::string ir = exec.dump();
    std::printf("\n%s\n", ir.c_str());
    CHECK(ir.find("flydsl_loom_decode_bf16") != std::string::npos);
    TEST_MAIN_END();
}
