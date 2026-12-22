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

void* alloc_rand_bf16(size_t bytes, uint32_t seed) {
    void* p = nullptr;
    if (!hip_ok(hipMalloc(&p, bytes), "hipMalloc rand")) return nullptr;
    const size_t n16 = (bytes + 1) / 2;
    std::vector<uint16_t> h(n16);
    uint32_t s = seed;
    for (size_t i = 0; i < n16; ++i) {
        s = s * 1664525u + 1013904223u;
        h[i] = static_cast<uint16_t>(((s >> 31) << 15) | ((0x7Au + ((s >> 24) & 3u)) << 7) | ((s >> 16) & 0x7Fu));
    }
    if (!hip_ok(hipMemcpy(p, h.data(), bytes, hipMemcpyHostToDevice), "H2D rand")) {
        (void)hipFree(p);
        return nullptr;
    }
    return p;
}

Status build_prefill_graph(const OpsetRegistry& opset,
                           int64_t m,
                           int64_t kv,
                           int64_t hq,
                           int64_t hkv,
                           int64_t d,
                           bool causal,
                           bool with_seq_len,
                           Graph& out_graph) {
    GraphBuilder gb(opset, "core", 2);
    uint32_t q = 0, k = 0, v = 0, seq = 0;
    if (Status st = gb.add_input("q", TensorDesc::make_dense(DType::BF16, {m, hq, d}), q); !st) return st;
    if (Status st = gb.add_input("k", TensorDesc::make_dense(DType::BF16, {kv, hkv, d}), k); !st) return st;
    if (Status st = gb.add_input("v", TensorDesc::make_dense(DType::BF16, {kv, hkv, d}), v); !st) return st;
    std::vector<uint32_t> ins = {q, k, v};
    if (with_seq_len) {
        if (Status st = gb.add_input("seq_len", TensorDesc::make_dense(DType::INT32, {1}), seq); !st) return st;
        ins = {q, k, v, seq};
    }
    AttrMap attrs;
    attrs.set("causal", causal);
    attrs.set("scale", 0.0);
    std::vector<uint32_t> outs;
    if (Status st = gb.add_node("core", "sdpa", ins, 1, attrs, {}, outs); !st) return st;
    if (Status st = gb.mark_output(outs[0], "y"); !st) return st;
    return gb.finalize(out_graph);
}

int run_parity_mode(const std::string& dir, const OpsetRegistry& opset, const KernelRegistry& kernels) {
    // meta.txt lines: <tag> <m> <kv> <hq> <hkv> <d> <causal>
    std::ifstream meta(dir + "/meta.txt");
    if (!meta) {
        std::fprintf(stderr, "Failed to open %s/meta.txt\n", dir.c_str());
        return 1;
    }

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));

    std::string tag;
    int64_t m = 0, kv = 0, hq = 0, hkv = 0, d = 0;
    int causal = 1;
    while (meta >> tag >> m >> kv >> hq >> hkv >> d >> causal) {
        const std::string prefix = dir + "/" + tag;
        std::vector<uint8_t> hq_b, hk_b, hv_b;
        CHECK(read_bytes(prefix + "_q.bin", hq_b));
        CHECK(read_bytes(prefix + "_k.bin", hk_b));
        CHECK(read_bytes(prefix + "_v.bin", hv_b));

        void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_y = nullptr;
        CHECK(hip_ok(hipMalloc(&d_q, hq_b.size()), "d_q"));
        CHECK(hip_ok(hipMalloc(&d_k, hk_b.size()), "d_k"));
        CHECK(hip_ok(hipMalloc(&d_v, hv_b.size()), "d_v"));
        CHECK(hip_ok(hipMalloc(&d_y, hq_b.size()), "d_y"));
        CHECK(hip_ok(hipMemcpy(d_q, hq_b.data(), hq_b.size(), hipMemcpyHostToDevice), "H2D q"));
        CHECK(hip_ok(hipMemcpy(d_k, hk_b.data(), hk_b.size(), hipMemcpyHostToDevice), "H2D k"));
        CHECK(hip_ok(hipMemcpy(d_v, hv_b.data(), hv_b.size(), hipMemcpyHostToDevice), "H2D v"));

        Graph g;
        CHECK(build_prefill_graph(opset, m, kv, hq, hkv, d, causal != 0, false, g).is_ok());

        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = "gfx1201";
        opts.enable_hip_graph = true;
        Executable exec;
        CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        const std::string ir = exec.dump();
        CHECK(ir.find("flydsl_loom_prefill_i8_bf16") != std::string::npos);

        Bindings b(exec);
        CHECK(b.set_input(0, d_q).is_ok());
        CHECK(b.set_input(1, d_k).is_ok());
        CHECK(b.set_input(2, d_v).is_ok());
        CHECK(b.set_output(0, d_y).is_ok());

        CHECK(exec.capture(b, stream).is_ok());
        CHECK(exec.run(b, stream).is_ok());
        std::vector<uint8_t> out(hq_b.size());
        CHECK(hip_ok(hipMemcpy(out.data(), d_y, out.size(), hipMemcpyDeviceToHost), "D2H y"));
        CHECK(write_bytes(prefix + "_out.bin", out.data(), out.size()));

        (void)hipFree(d_q);
        (void)hipFree(d_k);
        (void)hipFree(d_v);
        (void)hipFree(d_y);
    }

    // Live device seq_len cursor test: KV_CAP=1024, M=128, mutating seq_len 128->512->1024 inside ONE captured graph.
    {
        constexpr int64_t M = 128, KV_CAP = 1024, HQ = 16, HKV = 2, D = 128;
        const size_t q_bytes = static_cast<size_t>(M * HQ * D) * 2u;
        const size_t kv_bytes = static_cast<size_t>(KV_CAP * HKV * D) * 2u;
        void* d_q = alloc_rand_bf16(q_bytes, 444u);
        void* d_k = alloc_rand_bf16(kv_bytes, 555u);
        void* d_v = alloc_rand_bf16(kv_bytes, 666u);
        void* d_y = nullptr;
        int32_t* d_seq = nullptr;
        CHECK(d_q && d_k && d_v);
        CHECK(hip_ok(hipMalloc(&d_y, q_bytes), "d_y cur"));
        CHECK(hip_ok(hipMalloc(&d_seq, sizeof(int32_t)), "d_seq cur"));

        Graph g;
        CHECK(build_prefill_graph(opset, M, KV_CAP, HQ, HKV, D, true, true, g).is_ok());
        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = "gfx1201";
        opts.enable_hip_graph = true;
        Executable exec;
        CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        CHECK(exec.dump().find("flydsl_loom_prefill_i8_bf16") != std::string::npos);

        Bindings b(exec);
        CHECK(b.set_input(0, d_q).is_ok());
        CHECK(b.set_input(1, d_k).is_ok());
        CHECK(b.set_input(2, d_v).is_ok());
        CHECK(b.set_input(3, d_seq).is_ok());
        CHECK(b.set_output(0, d_y).is_ok());
        CHECK(exec.capture(b, stream).is_ok());

        for (int32_t sv : {128, 512, 1024}) {
            CHECK(hip_ok(hipMemcpy(d_seq, &sv, sizeof(int32_t), hipMemcpyHostToDevice), "H2D seq"));
            CHECK(exec.run(b, stream).is_ok());
            std::vector<uint16_t> h_y(static_cast<size_t>(M * HQ * D));
            CHECK(hip_ok(hipMemcpy(h_y.data(), d_y, q_bytes, hipMemcpyDeviceToHost), "D2H y cur"));
            int bad = 0;
            for (uint16_t bits : h_y) {
                if ((bits & 0x7F80u) == 0x7F80u) ++bad;
            }
            CHECK(bad == 0);
            std::printf("[PASS] cursor smoke M=128 KV_CAP=1024 seq_len=%d non_finite=%d\n", sv, bad);
        }
        CHECK(exec.hip_graph_replay_count() == 3);
        (void)hipFree(d_seq);
        (void)hipFree(d_q);
        (void)hipFree(d_k);
        (void)hipFree(d_v);
        (void)hipFree(d_y);
    }

    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}

int run_bench_mode(const OpsetRegistry& opset) {
    constexpr int64_t HQ = 16, HKV = 2, D = 128;
    const int64_t seq_list[] = {128, 256, 512, 1024, 2048, 4096};

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));
    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    CHECK(hip_ok(hipEventCreate(&ev_s), "ev_s"));
    CHECK(hip_ok(hipEventCreate(&ev_e), "ev_e"));

    std::printf("\n=== Loom Prefill i8 Bench (bf16, HQ=16, HKV=2, D=128, causal=1, incl. pack) ===\n");
    std::printf("  %-8s  %10s  %10s  %10s  %s\n", "SEQ_LEN", "med_us", "p10_us", "TFLOP/s", "variant");

    for (int64_t s : seq_list) {
        const size_t q_bytes = static_cast<size_t>(s * HQ * D) * 2u;
        const size_t kv_bytes = static_cast<size_t>(s * HKV * D) * 2u;
        void* d_q = alloc_rand_bf16(q_bytes, 11u);
        void* d_k = alloc_rand_bf16(kv_bytes, 22u);
        void* d_v = alloc_rand_bf16(kv_bytes, 33u);
        void* d_y = nullptr;
        CHECK(d_q && d_k && d_v);
        CHECK(hip_ok(hipMalloc(&d_y, q_bytes), "d_y"));

        const int batch = (s <= 512) ? 20 : (s <= 2048 ? 10 : 5);
        const int reps = 25;

        auto bench_variant = [&](const char* label, const char* variant) {
            Graph g;
            CHECK(build_prefill_graph(opset, s, s, HQ, HKV, D, true, false, g).is_ok());

            KernelRegistry local_kr;
            CHECK(register_flydsl_kernels_gfx1201(opset, local_kr).is_ok());
            local_kr.init_modules();
            if (variant) {
                DispatchTable dt;
                DispatchOverrideKey key;
                key.op_qualified_name = "core.sdpa@v2";
                key.dtypes_key = "bf16,bf16,bf16->bf16";
                key.shape_key = "*";
                key.attrs_key = "*";
                dt.set_winner(key, variant);
                local_kr.set_dispatch_table(std::move(dt));
            }

            CompileOptions opts;
            opts.device = DeviceType::Hip;
            opts.target_arch = "gfx1201";
            opts.preferred_backend = Backend::FlyDsl;
            opts.enable_hip_graph = true;
            Executable exec;
            CHECK(Executable::compile(g, opset, local_kr, opts, exec).is_ok());
            Bindings b(exec);
            CHECK(b.set_input(0, d_q).is_ok());
            CHECK(b.set_input(1, d_k).is_ok());
            CHECK(b.set_input(2, d_v).is_ok());
            CHECK(b.set_output(0, d_y).is_ok());

            hipGraph_t hg = nullptr;
            hipGraphExec_t hge = nullptr;
            CHECK(hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin cap"));
            for (int i = 0; i < batch; ++i) {
                CHECK(exec.run(b, stream).is_ok());
            }
            CHECK(hip_ok(hipStreamEndCapture(stream, &hg), "end cap"));
            CHECK(hip_ok(hipGraphInstantiate(&hge, hg, nullptr, nullptr, 0), "inst"));
            for (int w = 0; w < 5; ++w) CHECK(hip_ok(hipGraphLaunch(hge, stream), "warmup"));
            CHECK(hip_ok(hipStreamSynchronize(stream), "warmup sync"));

            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            for (int r = 0; r < reps; ++r) {
                CHECK(hip_ok(hipEventRecord(ev_s, stream), "ev_s"));
                CHECK(hip_ok(hipGraphLaunch(hge, stream), "launch"));
                CHECK(hip_ok(hipEventRecord(ev_e, stream), "ev_e"));
                CHECK(hip_ok(hipEventSynchronize(ev_e), "sync"));
                float ms = 0.0f;
                CHECK(hip_ok(hipEventElapsedTime(&ms, ev_s, ev_e), "elapsed"));
                samples.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(batch));
            }
            std::sort(samples.begin(), samples.end());
            const double med = samples[samples.size() / 2];
            const double p10 = samples[samples.size() / 10];
            // Causal attention FLOPs: 2 * HQ * S * S * D (QK^T + PV, halved for causal).
            const double flops = 2.0 * static_cast<double>(HQ) * static_cast<double>(s) * static_cast<double>(s) * static_cast<double>(D);
            const double tflops = med > 0.0 ? ((flops / 1e12) / (med / 1e6)) : 0.0;
            std::printf("  %-8lld  %10.2f  %10.2f  %10.2f  %s\n",
                        static_cast<long long>(s), med, p10, tflops, label);

            (void)hipGraphExecDestroy(hge);
            (void)hipGraphDestroy(hg);
        };

        bench_variant("loom_prefill_i8", "flydsl_loom_prefill_i8_bf16");
        if (s <= 1024) {
            bench_variant("sdpa_gqa128", "flydsl_sdpa_bf16_gqa128");
        }
        (void)hipFree(d_q);
        (void)hipFree(d_k);
        (void)hipFree(d_v);
        (void)hipFree(d_y);
    }

    (void)hipEventDestroy(ev_s);
    (void)hipEventDestroy(ev_e);
    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}

int run_smoke(const OpsetRegistry& opset, const KernelRegistry& kernels) {
    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));

    for (int64_t s : {100LL, 128LL, 512LL}) {
        constexpr int64_t HQ = 16, HKV = 2, D = 128;
        const size_t q_bytes = static_cast<size_t>(s * HQ * D) * 2u;
        const size_t kv_bytes = static_cast<size_t>(s * HKV * D) * 2u;
        void* d_q = alloc_rand_bf16(q_bytes, 101u + static_cast<uint32_t>(s));
        void* d_k = alloc_rand_bf16(kv_bytes, 202u + static_cast<uint32_t>(s));
        void* d_v = alloc_rand_bf16(kv_bytes, 303u + static_cast<uint32_t>(s));
        void* d_y = nullptr;
        CHECK(d_q && d_k && d_v);
        CHECK(hip_ok(hipMalloc(&d_y, q_bytes), "d_y"));

        Graph g;
        CHECK(build_prefill_graph(opset, s, s, HQ, HKV, D, true, false, g).is_ok());

        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = "gfx1201";
        opts.enable_hip_graph = true;
        Executable exec;
        CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        const std::string ir = exec.dump();
        CHECK(ir.find("flydsl_loom_prefill_i8_bf16") != std::string::npos);

        Bindings b(exec);
        CHECK(b.set_input(0, d_q).is_ok());
        CHECK(b.set_input(1, d_k).is_ok());
        CHECK(b.set_input(2, d_v).is_ok());
        CHECK(b.set_output(0, d_y).is_ok());

        CHECK(exec.capture(b, stream).is_ok());
        CHECK(exec.run(b, stream).is_ok());

        std::vector<uint16_t> h_y(static_cast<size_t>(s * HQ * D));
        CHECK(hip_ok(hipMemcpy(h_y.data(), d_y, q_bytes, hipMemcpyDeviceToHost), "D2H y"));
        int bad = 0;
        for (uint16_t bits : h_y) {
            if ((bits & 0x7F80u) == 0x7F80u) ++bad; // NaN or Inf in BF16
        }
        CHECK(bad == 0);
        std::printf("[PASS] smoke S=%lld non_finite=%d\n", static_cast<long long>(s), bad);

        (void)hipFree(d_q);
        (void)hipFree(d_k);
        (void)hipFree(d_v);
        (void)hipFree(d_y);
    }

    // Live device seq_len cursor test: KV_CAP=1024, M=128, mutating seq_len 128->512->1024 inside ONE captured graph.
    {
        constexpr int64_t M = 128, KV_CAP = 1024, HQ = 16, HKV = 2, D = 128;
        const size_t q_bytes = static_cast<size_t>(M * HQ * D) * 2u;
        const size_t kv_bytes = static_cast<size_t>(KV_CAP * HKV * D) * 2u;
        void* d_q = alloc_rand_bf16(q_bytes, 444u);
        void* d_k = alloc_rand_bf16(kv_bytes, 555u);
        void* d_v = alloc_rand_bf16(kv_bytes, 666u);
        void* d_y = nullptr;
        int32_t* d_seq = nullptr;
        CHECK(d_q && d_k && d_v);
        CHECK(hip_ok(hipMalloc(&d_y, q_bytes), "d_y cur"));
        CHECK(hip_ok(hipMalloc(&d_seq, sizeof(int32_t)), "d_seq cur"));

        Graph g;
        CHECK(build_prefill_graph(opset, M, KV_CAP, HQ, HKV, D, true, true, g).is_ok());
        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = "gfx1201";
        opts.enable_hip_graph = true;
        Executable exec;
        CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        CHECK(exec.dump().find("flydsl_loom_prefill_i8_bf16") != std::string::npos);

        Bindings b(exec);
        CHECK(b.set_input(0, d_q).is_ok());
        CHECK(b.set_input(1, d_k).is_ok());
        CHECK(b.set_input(2, d_v).is_ok());
        CHECK(b.set_input(3, d_seq).is_ok());
        CHECK(b.set_output(0, d_y).is_ok());
        CHECK(exec.capture(b, stream).is_ok());

        for (int32_t sv : {128, 512, 1024}) {
            CHECK(hip_ok(hipMemcpy(d_seq, &sv, sizeof(int32_t), hipMemcpyHostToDevice), "H2D seq"));
            CHECK(exec.run(b, stream).is_ok());
            std::vector<uint16_t> h_y(static_cast<size_t>(M * HQ * D));
            CHECK(hip_ok(hipMemcpy(h_y.data(), d_y, q_bytes, hipMemcpyDeviceToHost), "D2H y cur"));
            int bad = 0;
            for (uint16_t bits : h_y) {
                if ((bits & 0x7F80u) == 0x7F80u) ++bad;
            }
            CHECK(bad == 0);
            std::printf("[PASS] cursor smoke M=128 KV_CAP=1024 seq_len=%d non_finite=%d\n", sv, bad);
        }
        CHECK(exec.hip_graph_replay_count() == 3);
        (void)hipFree(d_seq);
        (void)hipFree(d_q);
        (void)hipFree(d_k);
        (void)hipFree(d_v);
        (void)hipFree(d_y);
    }

    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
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
    if (Status st = register_core_opset_v1(opset); !st) return 1;
    if (Status st = register_core_opset_v2(opset); !st) return 1;

    KernelRegistry kernels;
    if (Status st = register_flydsl_kernels_gfx1201(opset, kernels); !st) return 1;
    kernels.init_modules();

    if (argc >= 3 && std::string(argv[1]) == "--parity-dir") {
        return run_parity_mode(argv[2], opset, kernels);
    }
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        return run_bench_mode(opset);
    }
    return run_smoke(opset, kernels);
}
