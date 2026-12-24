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

int run_bench_mode(const OpsetRegistry& opset, const KernelRegistry& kernels, bool flush_mall) {
    constexpr int64_t HQ = 16, HKV = 2, D = 128;
    const int64_t kv_list[] = {128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    const size_t flush_bytes = flush_mall ? (128u * 1024u * 1024u) : 0u;
    void* d_flush = nullptr;
    if (flush_bytes > 0) CHECK(hip_ok(hipMalloc(&d_flush, flush_bytes), "d_flush"));

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));
    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    CHECK(hip_ok(hipEventCreate(&ev_s), "ev_s"));
    CHECK(hip_ok(hipEventCreate(&ev_e), "ev_e"));

    std::printf("\n=== Loom Decode Bench (bf16, HQ=16, HKV=2, D=128, flush_mall=%d) ===\n", flush_mall ? 1 : 0);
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

        void* d_q = alloc_rand(q_bytes, 1u);
        void* d_k = alloc_rand(kv_bytes, 2u);
        void* d_v = alloc_rand(kv_bytes, 3u);
        void* d_y = nullptr;
        CHECK(hip_ok(hipMalloc(&d_y, q_bytes), "d_y"));

        const int batch = (kv <= 1024) ? 50 : (kv <= 8192 ? 20 : 10);
        const int reps = 30;
        const int eff_batch = flush_mall ? 1 : batch;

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
            Bindings b(exec);
            CHECK(b.set_input(0, d_q).is_ok());
            CHECK(b.set_input(1, d_k).is_ok());
            CHECK(b.set_input(2, d_v).is_ok());
            CHECK(b.set_output(0, d_y).is_ok());

            // Capture eff_batch launches into one HIP Graph (zero per-call host wait inside window).
            hipGraph_t hg = nullptr;
            hipGraphExec_t hge = nullptr;
            CHECK(hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin cap"));
            for (int i = 0; i < eff_batch; ++i) {
                CHECK(exec.run(b, stream).is_ok());
            }
            CHECK(hip_ok(hipStreamEndCapture(stream, &hg), "end cap"));
            CHECK(hip_ok(hipGraphInstantiate(&hge, hg, nullptr, nullptr, 0), "inst"));
            for (int w = 0; w < 5; ++w) CHECK(hip_ok(hipGraphLaunch(hge, stream), "warmup"));
            CHECK(hip_ok(hipStreamSynchronize(stream), "warmup sync"));

            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            for (int r = 0; r < reps; ++r) {
                if (d_flush) {
                    CHECK(hip_ok(hipMemsetAsync(d_flush, r & 0xFF, flush_bytes, stream), "flush"));
                    CHECK(hip_ok(hipStreamSynchronize(stream), "flush sync"));
                }
                CHECK(hip_ok(hipEventRecord(ev_s, stream), "ev_s"));
                CHECK(hip_ok(hipGraphLaunch(hge, stream), "launch"));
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

            (void)hipGraphExecDestroy(hge);
            (void)hipGraphDestroy(hg);
        };

        bench_backend("loom_decode", Backend::FlyDsl, "flydsl_loom_decode_bf16");
        bench_backend("sdpa_gqa128", Backend::FlyDsl, "flydsl_sdpa_bf16_gqa128");
        (void)hipFree(d_q);
        (void)hipFree(d_k);
        (void)hipFree(d_v);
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

    for (int32_t seq : {seq0, 12}) {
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

} // namespace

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
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        const bool flush = (argc >= 3 && std::string(argv[2]) == "--flush");
        return run_bench_mode(opset, kernels, flush);
    }

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));
    test_sdpa_kv_gqa4(opset, kernels, stream);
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
