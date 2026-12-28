#include "loom/cpu_w4a8.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

using namespace loom;

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct Linear { const char* name; uint32_t N; uint32_t K; };
const Linear kLinears[] = {
    {"q_proj", 3072, 2304},
    {"k_proj", 1024, 2304},
    {"v_proj", 1024, 2304},
    {"k_proj_ctx", 1024, 2304},
    {"v_proj_ctx", 1024, 2304},
    {"o_proj", 2304, 3072},
    {"gate_proj", 9216, 2304},
    {"up_proj", 9216, 2304},
    {"down_proj", 2304, 9216},
};

struct Case {
    const char* name;
    uint32_t w_g_mode; // 0 = per-channel (K)
    uint32_t a_g;
    int32_t rot_block;
};

struct BuiltLinear {
    CpuW4A8Weights w;
    std::vector<uint16_t> x;
    CpuW4A8Act act;
    std::vector<uint16_t> y;
};

uint32_t xorshift(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

void run_case(CpuThreadPool& pool, const Case& c, int layers, int M, int iters, bool cold) {
    std::vector<BuiltLinear> all;
    all.reserve(static_cast<size_t>(layers) * 9);
    uint32_t rng = 0x12345678u;
    size_t weight_bytes = 0;
    for (int layer = 0; layer < layers; ++layer) {
        for (const auto& L : kLinears) {
            const uint32_t K = L.K, N = L.N;
            const uint32_t w_g = c.w_g_mode == 0 ? K : c.w_g_mode;
            const uint32_t groups = K / w_g;
            std::vector<uint32_t> words(static_cast<size_t>(N) * (K / 8));
            for (auto& w : words) w = xorshift(rng);
            std::vector<uint16_t> ws(static_cast<size_t>(N) * groups);
            for (size_t i = 0; i < ws.size(); ++i) {
                const float v = 0.01f + 0.003f * static_cast<float>((i * 7) % 19);
                uint32_t x = 0; std::memcpy(&x, &v, 4);
                const uint32_t sign = (x >> 16) & 0x8000u;
                const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
                uint32_t mant = (x & 0x7FFFFFu) + 0x1000u;
                ws[i] = static_cast<uint16_t>(exp <= 0 ? sign : (sign | (exp << 10) | (mant >> 13)));
            }
            BuiltLinear b;
            Status st = cpu_w4a8_pack_weights(words.data(), ws.data(), N, K, w_g, b.w);
            if (!st.is_ok()) {
                std::fprintf(stderr, "pack failed: %s\n", st.message.c_str());
                std::exit(1);
            }
            weight_bytes += b.w.packed.size() * 4u + b.w.scales.size() * 2u;
            b.x.resize(static_cast<size_t>(M) * K);
            for (size_t i = 0; i < b.x.size(); ++i) {
                // deterministic moderate BF16 values
                const float v = std::sin(static_cast<float>(i) * 0.017f) * 1.3f;
                uint32_t u = 0; std::memcpy(&u, &v, 4);
                u += 0x7FFFu + ((u >> 16) & 1u);
                b.x[i] = static_cast<uint16_t>(u >> 16);
            }
            st = cpu_w4a8_quantize_act(b.x.data(), static_cast<uint32_t>(M), K,
                                       c.a_g, std::min(w_g, c.a_g), c.rot_block, 1337u,
                                       b.act, &pool);
            if (!st.is_ok()) {
                std::fprintf(stderr, "quant failed: %s\n", st.message.c_str());
                std::exit(1);
            }
            b.y.resize(static_cast<size_t>(M) * N);
            all.push_back(std::move(b));
        }
    }

    double best_gemm = 1e9, sum_gemm = 0.0;
    std::vector<uint8_t> flush;
    if (cold) flush.resize(128ull * 1024ull * 1024ull, 1);
    for (int it = -1; it < iters; ++it) {
        if (cold && it >= 0) {
            volatile uint8_t* p = flush.data();
            for (size_t i = 0; i < flush.size(); i += 64) p[i] = static_cast<uint8_t>(it);
        }
        const double t0 = now_ms();
        for (auto& b : all) {
            (void)cpu_w4a8_linear_bf16(b.w, b.act, b.y.data(), &pool);
        }
        const double dt = now_ms() - t0;
        if (it >= 0) { best_gemm = std::min(best_gemm, dt); sum_gemm += dt; }
    }
    double best_quant = 1e9, sum_quant = 0.0;
    for (int it = -1; it < iters; ++it) {
        const double t0 = now_ms();
        for (auto& b : all) {
            const uint32_t K = b.w.K;
            const uint32_t wg = b.w.group_size;
            (void)cpu_w4a8_quantize_act(b.x.data(), static_cast<uint32_t>(M), K,
                                        c.a_g, std::min(wg, c.a_g), c.rot_block, 1337u,
                                        b.act, &pool);
        }
        const double dt = now_ms() - t0;
        if (it >= 0) { best_quant = std::min(best_quant, dt); sum_quant += dt; }
    }
    const double gflops = (2.0 * static_cast<double>(layers) * 87301248.0 * M);
    const double gemm_avg = sum_gemm / iters;
    std::printf("%-5s ag=%-3u rot=%-3d | gemm min=%6.3f avg=%6.3f ms (%6.1f GB/s %6.1f GOP/s) | quant min=%5.3f avg=%5.3f ms\n",
                c.name, c.a_g, c.rot_block, best_gemm, gemm_avg,
                weight_bytes / (best_gemm * 1e6), gflops / (best_gemm * 1e6),
                best_quant, sum_quant / iters);
}

} // namespace

int main(int argc, char** argv) {
    int threads = 8;
    int iters = 20;
    bool cold = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--cold") == 0) {
            cold = true;
        }
    }
#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#endif
    CpuThreadPool pool(threads, true);
    std::printf("CPU W4A8 AVX-512 VNNI bench: threads=%d M=8 layers=3%s\n",
                threads, cold ? " (cold L3)" : "");
    const Case cases[] = {
        {"g32", 32, 128, 128},
        {"g32", 32, 32, 128},
        {"g128", 128, 128, 128},
        {"g128", 128, 32, 128},
        {"pc", 0, 128, 128},
        {"pc", 0, 256, 128},
    };
    for (const auto& c : cases) run_case(pool, c, 3, 8, iters, cold);
    return 0;
}
