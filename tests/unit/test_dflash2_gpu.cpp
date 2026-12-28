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

void run_dflash2_dconv_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream,
                            int M, int H, int GS, int side) {
    const int NG = H / GS;
    std::mt19937 rng(1234u + static_cast<unsigned>(M * 31 + H + side * 7));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x(static_cast<size_t>(M) * H);
    std::vector<uint16_t> dyn(static_cast<size_t>(M) * 4 * NG);
    std::vector<uint16_t> base(static_cast<size_t>(2) * 2 * H);
    for (auto& v : x) v = f32_to_bf16_rn(nd(rng) * 0.5f);
    for (auto& v : dyn) v = f32_to_bf16_rn(nd(rng) * 0.25f);
    for (auto& v : base) v = f32_to_bf16_rn(1.0f + 0.25f * nd(rng));

    std::vector<uint16_t> ref(static_cast<size_t>(M) * H);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < H; ++c) {
            const int g = c / GS;
            const size_t xoff = static_cast<size_t>(m) * H + c;
            const float x0 = bf16_to_f32(x[xoff]);
            const float xp = (m > 0) ? bf16_to_f32(x[xoff - H]) : 0.0f;
            const float b0 = bf16_to_f32(base[static_cast<size_t>(side) * 2 * H + c]);
            const float b1 = bf16_to_f32(base[static_cast<size_t>(side) * 2 * H + H + c]);
            const size_t doff = static_cast<size_t>(m) * 4 * NG + static_cast<size_t>(side) * 2 * NG;
            const float d0 = bf16_to_f32(dyn[doff + g]);
            const float d1 = bf16_to_f32(dyn[doff + NG + g]);
            const float y = (b0 + d0) * x0 + (b1 + d1) * xp;
            ref[xoff] = f32_to_bf16_rn(y);
        }
    }

    auto make_dev = [](const std::vector<uint16_t>& v) -> void* {
        void* p = nullptr;
        CHECK(hipMalloc(&p, v.size() * sizeof(uint16_t)) == hipSuccess);
        CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* d_x = make_dev(x);
    void* d_dyn = make_dev(dyn);
    void* d_base = make_dev(base);
    void* d_y = nullptr;
    CHECK(hipMalloc(&d_y, ref.size() * sizeof(uint16_t)) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, td = 0, tb = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, H}), tx).is_ok());
    CHECK(gb.add_input("dyn", TensorDesc::make_dense(DType::BF16, {M, 4 * NG}), td).is_ok());
    CHECK(gb.add_input("base", TensorDesc::make_dense(DType::BF16, {2, 2, H}), tb).is_ok());
    AttrMap a;
    a.set("group_size", static_cast<int64_t>(GS));
    a.set("side", static_cast<int64_t>(side));
    std::vector<uint32_t> out;
    CHECK(gb.add_node("core", "dflash2_dconv", {tx, td, tb}, 1, a, {}, out).is_ok());
    CHECK(gb.mark_output(out[0], "y").is_ok());
    Graph graph;
    CHECK(gb.finalize(graph).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(graph, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[dflash2_dconv] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings bind(exec);
    CHECK(bind.set_input(0, d_x).is_ok());
    CHECK(bind.set_input(1, d_dyn).is_ok());
    CHECK(bind.set_input(2, d_base).is_ok());
    CHECK(bind.set_output(0, d_y).is_ok());
    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<uint16_t> got(ref.size());
    CHECK(hipMemcpy(got.data(), d_y, got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
    double err2 = 0.0, den = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = bf16_to_f32(got[i]);
        const double r = bf16_to_f32(ref[i]);
        err2 += (g - r) * (g - r);
        den += r * r;
        max_abs = std::max(max_abs, std::fabs(g - r));
    }
    const double rel = std::sqrt(err2) / (std::sqrt(den) + 1e-12);
    std::fprintf(stderr, "  [dflash2_dconv M=%d H=%d GS=%d side=%d] relL2=%.7f max_abs=%.6f\n",
                 M, H, GS, side, rel, max_abs);
    CHECK(rel < 0.002);
    CHECK(max_abs < 0.05);

    (void)hipFree(d_x);
    (void)hipFree(d_dyn);
    (void)hipFree(d_base);
    (void)hipFree(d_y);
}

void run_topk_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int rows = 3, V = 37, start_row = 1;
    const int M = rows + start_row;
    std::mt19937 rng(4321);
    std::uniform_int_distribution<int> dist(0, 15);
    std::vector<uint16_t> logits(static_cast<size_t>(M) * V);
    for (auto& v : logits) v = f32_to_bf16_rn(static_cast<float>(dist(rng)) * 0.25f - 2.0f);
    std::vector<int32_t> ref_c(static_cast<size_t>(rows) * 16);
    std::vector<float> ref_u(static_cast<size_t>(rows) * 16);
    std::vector<float> ref_m(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        std::vector<std::pair<float, int>> vals;
        double sum_all = 0.0;
        for (int v = 0; v < V; ++v) {
            vals.push_back({bf16_to_f32(logits[static_cast<size_t>(r + start_row) * V + v]), v});
        }
        std::sort(vals.begin(), vals.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const double mx = vals[0].first;
        for (int v = 0; v < V; ++v) {
            sum_all += std::exp(static_cast<double>(bf16_to_f32(logits[static_cast<size_t>(r + start_row) * V + v])) - mx);
        }
        double sum16 = 0.0;
        for (int k = 0; k < 16; ++k) {
            ref_u[static_cast<size_t>(r) * 16 + k] = vals[static_cast<size_t>(k)].first;
            ref_c[static_cast<size_t>(r) * 16 + k] = vals[static_cast<size_t>(k)].second;
            sum16 += std::exp(static_cast<double>(vals[static_cast<size_t>(k)].first) - mx);
        }
        ref_m[static_cast<size_t>(r)] = static_cast<float>(std::log(sum16) - std::log(sum_all));
    }
    void* d_lg = nullptr; void* d_c = nullptr; void* d_u = nullptr; void* d_m = nullptr;
    CHECK(hipMalloc(&d_lg, logits.size() * 2) == hipSuccess);
    CHECK(hipMemcpy(d_lg, logits.data(), logits.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&d_c, ref_c.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&d_u, ref_u.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&d_m, ref_m.size() * 4) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0;
    CHECK(gb.add_input("logits", TensorDesc::make_dense(DType::BF16, {M, V}), tx).is_ok());
    AttrMap a; a.set("start_row", static_cast<int64_t>(start_row)); a.set("top_k", static_cast<int64_t>(16));
    std::vector<uint32_t> out;
    CHECK(gb.add_node("core", "dflash2_topk", {tx}, 3, a, {}, out).is_ok());
    CHECK(gb.mark_output(out[0], "cand").is_ok());
    CHECK(gb.mark_output(out[1], "unary").is_ok());
    CHECK(gb.mark_output(out[2], "mass").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[dflash2_topk] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex); CHECK(b.set_input(0, d_lg).is_ok());
    CHECK(b.set_output(0, d_c).is_ok()); CHECK(b.set_output(1, d_u).is_ok());
    CHECK(b.set_output(2, d_m).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<int32_t> gc(ref_c.size()); std::vector<float> gu(ref_u.size());
    std::vector<float> gm(ref_m.size());
    CHECK(hipMemcpy(gc.data(), d_c, gc.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gu.data(), d_u, gu.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gm.data(), d_m, gm.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    int mism = 0; float maxdiff = 0.0f; float maxmdiff = 0.0f;
    for (size_t i = 0; i < ref_c.size(); ++i) {
        if (gc[i] != ref_c[i]) ++mism;
        maxdiff = std::max(maxdiff, std::fabs(gu[i] - ref_u[i]));
    }
    for (size_t i = 0; i < ref_m.size(); ++i) maxmdiff = std::max(maxmdiff, std::fabs(gm[i] - ref_m[i]));
    std::fprintf(stderr, "  [dflash2_topk] mismatches=%d max_diff=%.7f max_mass_diff=%.7f\n", mism, maxdiff, maxmdiff);
    CHECK(mism == 0); CHECK(maxdiff < 1e-5f); CHECK(maxmdiff < 1e-4f);
    (void)hipFree(d_lg); (void)hipFree(d_c); (void)hipFree(d_u); (void)hipFree(d_m);
}

void run_lattice_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int V = 32, R = 256, start_row = 1, rows = 3, M = rows + start_row;
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    auto fill_bf = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_rn(nd(rng));
        return v;
    };
    std::vector<uint16_t> P = fill_bf(static_cast<size_t>(V) * R);
    std::vector<uint16_t> S = fill_bf(static_cast<size_t>(V) * R);
    std::vector<uint16_t> HP = fill_bf(static_cast<size_t>(M) * R);
    std::vector<int32_t> cand(static_cast<size_t>(rows) * 16);
    for (auto& c : cand) c = static_cast<int32_t>(rng() % V);
    std::vector<float> unary(static_cast<size_t>(rows) * 16);
    for (auto& u : unary) u = nd(rng);
    int32_t anchor = 5;
    std::vector<float> mass(static_cast<size_t>(rows));
    for (int t = 0; t < rows; ++t) mass[static_cast<size_t>(t)] = -0.25f - 0.1f * static_cast<float>(t);
    std::vector<float> ref(static_cast<size_t>(rows) * 256, 0.0f);
    for (int t = 0; t < rows; ++t) {
        for (int p = 0; p < 16; ++p) {
            if (t == 0 && p != 0) continue;
            const int pred = (t == 0) ? anchor : cand[static_cast<size_t>(t - 1) * 16 + p];
            double raw[16];
            double mx = -1e300;
            for (int cc = 0; cc < 16; ++cc) {
                const int succ = cand[static_cast<size_t>(t) * 16 + cc];
                double d2 = 0.0;
                for (int r = 0; r < R; ++r) {
                    const double a = static_cast<double>(bf16_to_f32(P[static_cast<size_t>(pred) * R + r])) *
                                     bf16_to_f32(HP[static_cast<size_t>(t + start_row) * R + r]);
                    d2 += a * bf16_to_f32(S[static_cast<size_t>(succ) * R + r]);
                }
                raw[cc] = d2 + unary[static_cast<size_t>(t) * 16 + cc];
                mx = std::max(mx, raw[cc]);
            }
            double esum = 0.0;
            for (int cc = 0; cc < 16; ++cc) esum += std::exp(raw[cc] - mx);
            const double lse = mx + std::log(esum);
            for (int cc = 0; cc < 16; ++cc) {
                ref[(static_cast<size_t>(t) * 16 + p) * 16 + cc] =
                    static_cast<float>(raw[cc] - lse + mass[static_cast<size_t>(t)]);
            }
        }
    }
    auto dev = [](const std::vector<uint16_t>& v) {
        void* p = nullptr; CHECK(hipMalloc(&p, v.size() * 2) == hipSuccess);
        CHECK(hipMemcpy(p, v.data(), v.size() * 2, hipMemcpyHostToDevice) == hipSuccess); return p;
    };
    void* dP = dev(P); void* dS = dev(S); void* dHP = dev(HP);
    void* dC = nullptr; void* dU = nullptr; void* dM = nullptr; void* dA = nullptr; void* dO = nullptr;
    CHECK(hipMalloc(&dC, cand.size() * 4) == hipSuccess);
    CHECK(hipMemcpy(dC, cand.data(), cand.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dU, unary.size() * 4) == hipSuccess);
    CHECK(hipMemcpy(dU, unary.data(), unary.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dM, mass.size() * 4) == hipSuccess);
    CHECK(hipMemcpy(dM, mass.data(), mass.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dA, 4) == hipSuccess);
    CHECK(hipMemcpy(dA, &anchor, 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dO, ref.size() * 4) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tP = 0, tS = 0, tHP = 0, tC = 0, tU = 0, tM = 0, tA = 0;
    CHECK(gb.add_input("p", TensorDesc::make_dense(DType::BF16, {V, R}), tP).is_ok());
    CHECK(gb.add_input("s", TensorDesc::make_dense(DType::BF16, {V, R}), tS).is_ok());
    CHECK(gb.add_input("hp", TensorDesc::make_dense(DType::BF16, {M, R}), tHP).is_ok());
    CHECK(gb.add_input("cand", TensorDesc::make_dense(DType::INT32, {rows, 16}), tC).is_ok());
    CHECK(gb.add_input("unary", TensorDesc::make_dense(DType::FP32, {rows, 16}), tU).is_ok());
    CHECK(gb.add_input("mass", TensorDesc::make_dense(DType::FP32, {rows}), tM).is_ok());
    CHECK(gb.add_input("anchor", TensorDesc::make_dense(DType::INT32, {1}), tA).is_ok());
    AttrMap a; a.set("start_row", static_cast<int64_t>(start_row));
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "dflash2_lattice", {tP, tS, tHP, tC, tU, tM, tA}, 1, a, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "scores").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[dflash2_lattice] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, dP).is_ok()); CHECK(b.set_input(1, dS).is_ok()); CHECK(b.set_input(2, dHP).is_ok());
    CHECK(b.set_input(3, dC).is_ok()); CHECK(b.set_input(4, dU).is_ok()); CHECK(b.set_input(5, dM).is_ok());
    CHECK(b.set_input(6, dA).is_ok());
    CHECK(b.set_output(0, dO).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<float> got(ref.size());
    CHECK(hipMemcpy(got.data(), dO, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    double err2 = 0.0, den = 0.0, maxa = 0.0;
    for (int t = 0; t < rows; ++t) {
        for (int p = 0; p < 16; ++p) {
            if (t == 0 && p != 0) continue;
            for (int cc = 0; cc < 16; ++cc) {
                const size_t i = (static_cast<size_t>(t) * 16 + p) * 16 + cc;
                const double e = got[i] - ref[i];
                err2 += e * e; den += static_cast<double>(ref[i]) * ref[i];
                maxa = std::max(maxa, std::fabs(e));
            }
        }
    }
    const double rel = std::sqrt(err2) / (std::sqrt(den) + 1e-12);
    std::fprintf(stderr, "  [dflash2_lattice] relL2=%.6f max_abs=%.6f\n", rel, maxa);
    CHECK(rel < 0.002);
    (void)hipFree(dP); (void)hipFree(dS); (void)hipFree(dHP);
    (void)hipFree(dC); (void)hipFree(dU); (void)hipFree(dM); (void)hipFree(dA); (void)hipFree(dO);
}

void run_commit_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int H = 32, M = 16, n = 5;
    std::mt19937 rng(555);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> bak(6 * H), gat(M * H), ref(6 * H);
    for (auto& v : bak) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : gat) v = f32_to_bf16_rn(nd(rng));
    for (int j = 0; j < 6; ++j) {
        const int idx = n + j;
        for (int c = 0; c < H; ++c) {
            ref[static_cast<size_t>(j) * H + c] =
                idx < 6 ? bak[static_cast<size_t>(idx) * H + c] : gat[static_cast<size_t>(idx - 6) * H + c];
        }
    }
    auto dev = [](const std::vector<uint16_t>& v) {
        void* p = nullptr; CHECK(hipMalloc(&p, v.size() * 2) == hipSuccess);
        CHECK(hipMemcpy(p, v.data(), v.size() * 2, hipMemcpyHostToDevice) == hipSuccess); return p;
    };
    void* dB = dev(bak); void* dG = dev(gat);
    int32_t cnt = n; int32_t identity[M];
    for (int i = 0; i < M; ++i) identity[i] = i;
    void* dN = nullptr; void* dO = nullptr; void* dPath = nullptr;
    CHECK(hipMalloc(&dN, 4) == hipSuccess);
    CHECK(hipMemcpy(dN, &cnt, 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dPath, sizeof(identity)) == hipSuccess);
    CHECK(hipMemcpy(dPath, identity, sizeof(identity), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dO, ref.size() * 2) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tB = 0, tG = 0, tN = 0, tP = 0;
    CHECK(gb.add_input("b", TensorDesc::make_dense(DType::BF16, {6, H}), tB).is_ok());
    CHECK(gb.add_input("g", TensorDesc::make_dense(DType::BF16, {M, H}), tG).is_ok());
    CHECK(gb.add_input("n", TensorDesc::make_dense(DType::INT32, {1}), tN).is_ok());
    CHECK(gb.add_input("path", TensorDesc::make_dense(DType::INT32, {M}), tP).is_ok());
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "lfm3_shortconv_commit", {tB, tG, tN, tP}, 1, AttrMap{}, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "state").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[lfm3_shortconv_commit] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, dB).is_ok()); CHECK(b.set_input(1, dG).is_ok()); CHECK(b.set_input(2, dN).is_ok());
    CHECK(b.set_input(3, dPath).is_ok());
    CHECK(b.set_output(0, dO).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<uint16_t> got(ref.size());
    CHECK(hipMemcpy(got.data(), dO, got.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
    int mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) if (got[i] != ref[i]) ++mism;
    std::fprintf(stderr, "  [lfm3_shortconv_commit] mismatches=%d\n", mism);
    CHECK(mism == 0);
    (void)hipFree(dB); (void)hipFree(dG); (void)hipFree(dN); (void)hipFree(dO);
}

void run_top2_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int M = 4, N = 41;
    std::vector<uint16_t> logits(static_cast<size_t>(M) * N);
    for (int r = 0; r < M; ++r) {
        for (int i = 0; i < N; ++i) {
            const float v = 0.25f * static_cast<float>(((r * 11 + i * 7) % 23) - 11);
            logits[static_cast<size_t>(r) * N + i] = f32_to_bf16_rn(v);
        }
    }
    // Explicit tie for the maximum in row 0 (lowest index must win, margin 0).
    logits[0 * N + 5] = f32_to_bf16_rn(4.0f);
    logits[0 * N + 20] = f32_to_bf16_rn(4.0f);
    std::vector<int32_t> ref_arg(static_cast<size_t>(M), 0);
    std::vector<float> ref_margin(static_cast<size_t>(M), 0.0f);
    for (int r = 0; r < M; ++r) {
        int best_i = -1, second_i = -1;
        float b1 = -3.402823466e38f, b2 = -3.402823466e38f;
        for (int i = 0; i < N; ++i) {
            const float v = bf16_to_f32(logits[static_cast<size_t>(r) * N + i]);
            if (v > b1 || (v == b1 && i < best_i)) {
                b2 = b1;
                second_i = best_i;
                b1 = v;
                best_i = i;
            } else if (v > b2) {
                b2 = v;
                second_i = i;
            }
        }
        ref_arg[static_cast<size_t>(r)] = best_i;
        ref_margin[static_cast<size_t>(r)] = b1 - b2;
    }
    void* d_lg = nullptr;
    void* d_arg = nullptr;
    void* d_margin = nullptr;
    CHECK(hipMalloc(&d_lg, logits.size() * 2) == hipSuccess);
    CHECK(hipMemcpy(d_lg, logits.data(), logits.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&d_arg, static_cast<size_t>(M) * 4) == hipSuccess);
    CHECK(hipMalloc(&d_margin, static_cast<size_t>(M) * 4) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0;
    CHECK(gb.add_input("logits", TensorDesc::make_dense(DType::BF16, {M, N}), tx).is_ok());
    std::vector<uint32_t> out;
    CHECK(gb.add_node("core", "dflash2_top2", {tx}, 2, AttrMap{}, {}, out).is_ok());
    CHECK(gb.mark_output(out[0], "argmax").is_ok());
    CHECK(gb.mark_output(out[1], "margin").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable ex;
    Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[dflash2_top2] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, d_lg).is_ok());
    CHECK(b.set_output(0, d_arg).is_ok());
    CHECK(b.set_output(1, d_margin).is_ok());
    CHECK(ex.run(b, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<int32_t> got_arg(static_cast<size_t>(M));
    std::vector<float> got_margin(static_cast<size_t>(M));
    CHECK(hipMemcpy(got_arg.data(), d_arg, got_arg.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(got_margin.data(), d_margin, got_margin.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    int mism = 0;
    float max_diff = 0.0f;
    for (int r = 0; r < M; ++r) {
        if (got_arg[static_cast<size_t>(r)] != ref_arg[static_cast<size_t>(r)]) ++mism;
        max_diff = std::max(max_diff, std::fabs(got_margin[static_cast<size_t>(r)] - ref_margin[static_cast<size_t>(r)]));
    }
    std::fprintf(stderr, "  [dflash2_top2] mismatches=%d max_margin_diff=%.7f\n", mism, max_diff);
    CHECK(mism == 0);
    CHECK(max_diff < 1e-5f);
    (void)hipFree(d_lg);
    (void)hipFree(d_arg);
    (void)hipFree(d_margin);
}

void run_tree_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int rows = 5, B = rows + 1, V = 40, nodes = 4, max_depth = 4;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> lpo(static_cast<size_t>(rows) * 16 * 16);
    for (auto& v : lpo) v = nd(rng);
    std::vector<int32_t> cand(static_cast<size_t>(rows) * 16);
    for (size_t i = 0; i < cand.size(); ++i) cand[i] = static_cast<int32_t>((i * 7 + 3) % V);
    const int32_t anchor = 9;
    // CPU best-first reference.
    std::vector<int32_t> ref_tok(B, anchor), ref_par(B, -1), ref_dep(B, 0), ref_anc(B, 1);
    struct NodeInfo { int depth = 0, pc = 0, anc = 1; float op = 100.0f; };
    struct FEntry { float score; int parent; int pc; int depth; };
    NodeInfo ninfo[16];
    ninfo[0] = {0, 0, 1, 0.0f};
    std::vector<FEntry> frontier;
    for (int c = 0; c < 16; ++c) frontier.push_back({lpo[c], 0, c, 1});
    const int nn = std::min(nodes, rows);
    for (int n = 1; n <= nn; ++n) {
        int best = -1;
        for (int i = 0; i < static_cast<int>(frontier.size()); ++i) {
            if (frontier[static_cast<size_t>(i)].score > -3.4e38f &&
                (best < 0 || frontier[static_cast<size_t>(i)].score > frontier[static_cast<size_t>(best)].score)) {
                best = i;
            }
        }
        if (best < 0) break;
        const FEntry e = frontier[static_cast<size_t>(best)];
        const int anc = ninfo[e.parent].anc | (1 << n);
        ninfo[n].depth = e.depth;
        ninfo[n].pc = e.pc;
        ninfo[n].anc = anc;
        ninfo[n].op = e.score;
        ref_tok[n] = cand[static_cast<size_t>(e.depth - 1) * 16 + e.pc];
        ref_par[n] = e.parent;
        ref_dep[n] = e.depth;
        ref_anc[n] = anc;
        frontier[static_cast<size_t>(best)].score = -3.402823466e38f;
        if (e.depth < max_depth && n < nn) {
            for (int c2 = 0; c2 < 16; ++c2) {
                const size_t idx = (static_cast<size_t>(e.depth) * 16 + e.pc) * 16 + c2;
                frontier.push_back({e.score + lpo[idx], n, c2, e.depth + 1});
            }
        }
    }
    auto dev_buf = [](const void* data, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        if (data) CHECK(hipMemcpy(p, data, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* d_lpo = dev_buf(lpo.data(), lpo.size() * 4);
    void* d_cand = dev_buf(cand.data(), cand.size() * 4);
    void* d_anchor = dev_buf(&anchor, 4);
    void* d_tok = dev_buf(nullptr, B * 4);
    void* d_par = dev_buf(nullptr, B * 4);
    void* d_dep = dev_buf(nullptr, B * 4);
    void* d_anc = dev_buf(nullptr, B * 4);
    GraphBuilder gb(opset, "core", 2);
    uint32_t t_lpo = 0, t_cand = 0, t_anchor = 0;
    CHECK(gb.add_input("lpo", TensorDesc::make_dense(DType::FP32, {rows, 16, 16}), t_lpo).is_ok());
    CHECK(gb.add_input("cand", TensorDesc::make_dense(DType::INT32, {rows, 16}), t_cand).is_ok());
    CHECK(gb.add_input("anchor", TensorDesc::make_dense(DType::INT32, {1}), t_anchor).is_ok());
    AttrMap a;
    a.set("nodes", static_cast<int64_t>(nodes));
    a.set("max_depth", static_cast<int64_t>(max_depth));
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "dflash2_tree", {t_lpo, t_cand, t_anchor}, 4, a, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "tok").is_ok());
    CHECK(gb.mark_output(o[1], "par").is_ok());
    CHECK(gb.mark_output(o[2], "dep").is_ok());
    CHECK(gb.mark_output(o[3], "anc").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[dflash2_tree] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, d_lpo).is_ok()); CHECK(b.set_input(1, d_cand).is_ok()); CHECK(b.set_input(2, d_anchor).is_ok());
    CHECK(b.set_output(0, d_tok).is_ok()); CHECK(b.set_output(1, d_par).is_ok());
    CHECK(b.set_output(2, d_dep).is_ok()); CHECK(b.set_output(3, d_anc).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<int32_t> gtok(B), gpar(B), gdep(B), ganc(B);
    CHECK(hipMemcpy(gtok.data(), d_tok, B * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gpar.data(), d_par, B * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gdep.data(), d_dep, B * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(ganc.data(), d_anc, B * 4, hipMemcpyDeviceToHost) == hipSuccess);
    int mism = 0;
    for (int i = 0; i < B; ++i) {
        if (gtok[static_cast<size_t>(i)] != ref_tok[static_cast<size_t>(i)] ||
            gpar[static_cast<size_t>(i)] != ref_par[static_cast<size_t>(i)] ||
            gdep[static_cast<size_t>(i)] != ref_dep[static_cast<size_t>(i)] ||
            ganc[static_cast<size_t>(i)] != ref_anc[static_cast<size_t>(i)]) ++mism;
    }
    std::fprintf(stderr, "  [dflash2_tree] mismatches=%d\n", mism);
    CHECK(mism == 0);
    (void)hipFree(d_lpo); (void)hipFree(d_cand); (void)hipFree(d_anchor);
    (void)hipFree(d_tok); (void)hipFree(d_par); (void)hipFree(d_dep); (void)hipFree(d_anc);
}

void run_shortconv_tree_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int M = 6, H = 32;
    std::mt19937 rng(888);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<uint16_t> X(M * H), W(H * 7), ST(6 * H), ref(M * H);
    for (auto& v : X) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : W) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : ST) v = f32_to_bf16_rn(nd(rng));
    const int par[6] = {-1, 0, 0, 1, 1, 2};
    const int dep[6] = {0, 1, 1, 2, 2, 2};
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < H; ++c) {
            float vals[7];
            int node = m;
            for (int i = 0; i < 7; ++i) {
                if (node >= 0) {
                    vals[6 - i] = bf16_to_f32(X[static_cast<size_t>(node) * H + c]);
                    node = par[node];
                } else {
                    const int si = 6 - i + dep[m];
                    vals[6 - i] = bf16_to_f32(ST[static_cast<size_t>(si) * H + c]);
                }
            }
            float acc = 0.0f;
            for (int j = 0; j < 7; ++j) {
                acc = acc + vals[j] * bf16_to_f32(W[static_cast<size_t>(c) * 7 + j]);
            }
            ref[static_cast<size_t>(m) * H + c] = f32_to_bf16_rn(acc);
        }
    }
    auto dev = [](const std::vector<uint16_t>& v) {
        void* p = nullptr; CHECK(hipMalloc(&p, v.size() * 2) == hipSuccess);
        CHECK(hipMemcpy(p, v.data(), v.size() * 2, hipMemcpyHostToDevice) == hipSuccess); return p;
    };
    void* dX = dev(X); void* dW = dev(W); void* dST = dev(ST);
    void* dP = nullptr; void* dD = nullptr; void* dY = nullptr;
    CHECK(hipMalloc(&dP, sizeof(par)) == hipSuccess);
    CHECK(hipMemcpy(dP, par, sizeof(par), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dD, sizeof(dep)) == hipSuccess);
    CHECK(hipMemcpy(dD, dep, sizeof(dep), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dY, ref.size() * 2) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, tw = 0, ts = 0, tp = 0, td = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, H}), tx).is_ok());
    CHECK(gb.add_input("w", TensorDesc::make_dense(DType::BF16, {H, 1, 7}), tw).is_ok());
    CHECK(gb.add_input("st", TensorDesc::make_dense(DType::BF16, {6, H}), ts).is_ok());
    CHECK(gb.add_input("par", TensorDesc::make_dense(DType::INT32, {M}), tp).is_ok());
    CHECK(gb.add_input("dep", TensorDesc::make_dense(DType::INT32, {M}), td).is_ok());
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "lfm3_shortconv_tree", {tx, tw, ts, tp, td}, 1, AttrMap{}, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "y").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[lfm3_shortconv_tree] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, dX).is_ok()); CHECK(b.set_input(1, dW).is_ok()); CHECK(b.set_input(2, dST).is_ok());
    CHECK(b.set_input(3, dP).is_ok()); CHECK(b.set_input(4, dD).is_ok());
    CHECK(b.set_output(0, dY).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<uint16_t> got(ref.size());
    CHECK(hipMemcpy(got.data(), dY, got.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
    int mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) if (got[i] != ref[i]) ++mism;
    std::fprintf(stderr, "  [lfm3_shortconv_tree] mismatches=%d\n", mism);
    CHECK(mism == 0);
    (void)hipFree(dX); (void)hipFree(dW); (void)hipFree(dST);
    (void)hipFree(dP); (void)hipFree(dD); (void)hipFree(dY);
}

void run_commit_path_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int H = 32, M = 8, n = 4;
    const int path[8] = {0, 3, 1, 5, 0, 0, 0, 0};
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> bak(6 * H), gat(M * H), ref(6 * H);
    for (auto& v : bak) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : gat) v = f32_to_bf16_rn(nd(rng));
    for (int j = 0; j < 6; ++j) {
        const int idx = n + j;
        for (int c = 0; c < H; ++c) {
            ref[static_cast<size_t>(j) * H + c] =
                idx < 6 ? bak[static_cast<size_t>(idx) * H + c]
                        : gat[static_cast<size_t>(path[idx - 6]) * H + c];
        }
    }
    auto dev = [](const void* d, size_t bytes) {
        void* p = nullptr; CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, d, bytes, hipMemcpyHostToDevice) == hipSuccess); return p;
    };
    void* dB = dev(bak.data(), bak.size() * 2);
    void* dG = dev(gat.data(), gat.size() * 2);
    void* dPath = dev(path, sizeof(path));
    int32_t cnt = n;
    void* dN = dev(&cnt, 4);
    void* dO = nullptr; CHECK(hipMalloc(&dO, ref.size() * 2) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tB = 0, tG = 0, tN = 0, tP = 0;
    CHECK(gb.add_input("b", TensorDesc::make_dense(DType::BF16, {6, H}), tB).is_ok());
    CHECK(gb.add_input("g", TensorDesc::make_dense(DType::BF16, {M, H}), tG).is_ok());
    CHECK(gb.add_input("n", TensorDesc::make_dense(DType::INT32, {1}), tN).is_ok());
    CHECK(gb.add_input("path", TensorDesc::make_dense(DType::INT32, {M}), tP).is_ok());
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "lfm3_shortconv_commit", {tB, tG, tN, tP}, 1, AttrMap{}, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "state").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[lfm3_shortconv_commit path] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, dB).is_ok()); CHECK(b.set_input(1, dG).is_ok());
    CHECK(b.set_input(2, dN).is_ok()); CHECK(b.set_input(3, dPath).is_ok());
    CHECK(b.set_output(0, dO).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<uint16_t> got(ref.size());
    CHECK(hipMemcpy(got.data(), dO, got.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
    int mism = 0;
    for (size_t i = 0; i < ref.size(); ++i) if (got[i] != ref[i]) ++mism;
    std::fprintf(stderr, "  [lfm3_shortconv_commit path] mismatches=%d\n", mism);
    CHECK(mism == 0);
    (void)hipFree(dB); (void)hipFree(dG); (void)hipFree(dPath);
    (void)hipFree(dN); (void)hipFree(dO);
}

void run_gather_compact_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int M = 6, H = 16, HKV = 2, D = 8, KV_CAP = 16, prefix = 6;
    std::mt19937 rng(111);
    std::uniform_int_distribution<int> dist(-1000, 1000);
    std::vector<uint16_t> src(M * H), ref_g(M * H);
    for (auto& v : src) v = f32_to_bf16_rn(static_cast<float>(dist(rng)) * 0.001f);
    const int32_t rows[M] = {4, 0, 5, 2, 1, 3};
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < H; ++c) ref_g[m * H + c] = src[rows[m] * H + c];
    std::vector<uint16_t> K(KV_CAP * HKV * D), V(KV_CAP * HKV * D), refK = K, refV = V;
    for (auto& v : K) v = f32_to_bf16_rn(static_cast<float>(dist(rng)) * 0.001f);
    for (auto& v : V) v = f32_to_bf16_rn(static_cast<float>(dist(rng)) * 0.001f);
    refK = K; refV = V;
    const int32_t path[4] = {0, 2, 3, 7};
    const int32_t cnt = 4;
    const int32_t base_pos[1] = {prefix};
    const int row_elems = HKV * D;
    for (int i = 1; i < cnt; ++i) {
        if (path[i] == i) continue;
        std::memcpy(&refK[static_cast<size_t>(prefix + i) * row_elems],
                    &refK[static_cast<size_t>(prefix + path[i]) * row_elems],
                    static_cast<size_t>(row_elems) * 2);
        std::memcpy(&refV[static_cast<size_t>(prefix + i) * row_elems],
                    &refV[static_cast<size_t>(prefix + path[i]) * row_elems],
                    static_cast<size_t>(row_elems) * 2);
    }
    auto dev = [](const void* d, size_t bytes) {
        void* p = nullptr; CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, d, bytes, hipMemcpyHostToDevice) == hipSuccess); return p;
    };
    // gather graph
    {
        void* dS = dev(src.data(), src.size() * 2);
        void* dR = dev(rows, sizeof(rows));
        void* dO = nullptr; CHECK(hipMalloc(&dO, ref_g.size() * 2) == hipSuccess);
        GraphBuilder gb(opset, "core", 2);
        uint32_t ts = 0, tr = 0;
        CHECK(gb.add_input("src", TensorDesc::make_dense(DType::BF16, {M, H}), ts).is_ok());
        CHECK(gb.add_input("rows", TensorDesc::make_dense(DType::INT32, {M}), tr).is_ok());
        std::vector<uint32_t> o;
        CHECK(gb.add_node("core", "dflash2_gather_rows", {ts, tr}, 1, AttrMap{}, {}, o).is_ok());
        CHECK(gb.mark_output(o[0], "out").is_ok());
        Graph g; CHECK(gb.finalize(g).is_ok());
        CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
        Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
        if (!st) std::fprintf(stderr, "[dflash2_gather_rows] compile failed: %s\n", st.message.c_str());
        CHECK(st.is_ok());
        Bindings b(ex);
        CHECK(b.set_input(0, dS).is_ok()); CHECK(b.set_input(1, dR).is_ok()); CHECK(b.set_output(0, dO).is_ok());
        CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
        std::vector<uint16_t> got(ref_g.size());
        CHECK(hipMemcpy(got.data(), dO, got.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        int mism = 0;
        for (size_t i = 0; i < ref_g.size(); ++i) if (got[i] != ref_g[i]) ++mism;
        std::fprintf(stderr, "  [dflash2_gather_rows] mismatches=%d\n", mism);
        CHECK(mism == 0);
        (void)hipFree(dS); (void)hipFree(dR); (void)hipFree(dO);
    }
    // kv compact graph
    {
        void* dK = dev(K.data(), K.size() * 2);
        void* dV = dev(V.data(), V.size() * 2);
        void* dPA = dev(path, sizeof(path));
        void* dC = dev(&cnt, 4);
        void* dB = dev(base_pos, sizeof(base_pos));
        void* dST = nullptr; CHECK(hipMalloc(&dST, 4) == hipSuccess);
        GraphBuilder gb(opset, "core", 2);
        uint32_t tk = 0, tv = 0, tp = 0, tc = 0, tb = 0;
        CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {KV_CAP, HKV, D}), tk).is_ok());
        CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {KV_CAP, HKV, D}), tv).is_ok());
        CHECK(gb.add_input("path", TensorDesc::make_dense(DType::INT32, {4}), tp).is_ok());
        CHECK(gb.add_input("cnt", TensorDesc::make_dense(DType::INT32, {1}), tc).is_ok());
        CHECK(gb.add_input("base_pos", TensorDesc::make_dense(DType::INT32, {1}), tb).is_ok());
        std::vector<uint32_t> o;
        CHECK(gb.add_node("core", "kv_tree_compact", {tk, tv, tp, tc, tb}, 1, AttrMap{}, {}, o).is_ok());
        CHECK(gb.mark_output(o[0], "status").is_ok());
        Graph g; CHECK(gb.finalize(g).is_ok());
        CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
        Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
        if (!st) std::fprintf(stderr, "[kv_tree_compact] compile failed: %s\n", st.message.c_str());
        CHECK(st.is_ok());
        Bindings b(ex);
        CHECK(b.set_input(0, dK).is_ok()); CHECK(b.set_input(1, dV).is_ok());
        CHECK(b.set_input(2, dPA).is_ok()); CHECK(b.set_input(3, dC).is_ok());
        CHECK(b.set_input(4, dB).is_ok());
        CHECK(b.set_output(0, dST).is_ok());
        CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
        std::vector<uint16_t> gotK(K.size()), gotV(V.size());
        CHECK(hipMemcpy(gotK.data(), dK, gotK.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(gotV.data(), dV, gotV.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        int mism = 0;
        for (size_t i = 0; i < refK.size(); ++i) {
            if (gotK[i] != refK[i] || gotV[i] != refV[i]) ++mism;
        }
        std::fprintf(stderr, "  [kv_tree_compact] mismatches=%d\n", mism);
        CHECK(mism == 0);
        (void)hipFree(dK); (void)hipFree(dV); (void)hipFree(dPA); (void)hipFree(dC); (void)hipFree(dB); (void)hipFree(dST);
    }
}

void run_sdpa_tree_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    const int M = 6, HQ = 16, HKV = 4, D = 128, KV_CAP = 40, prefix = 12, seq = prefix + M, W = 5;
    std::mt19937 rng(222);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> Q(M * HQ * D), K(KV_CAP * HKV * D), V(KV_CAP * HKV * D);
    for (auto& v : Q) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : K) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : V) v = f32_to_bf16_rn(nd(rng));
    const int32_t dep[M] = {0, 1, 1, 2, 2, 1};
    const int32_t anc[M] = {1, 3, 5, 15, 21, 33};
    std::vector<float> ref(M * HQ * D, 0.0f);
    const double scale = 1.0 / std::sqrt(128.0);
    for (int m = 0; m < M; ++m) {
        const int qpos = prefix + dep[m];
        for (int hq = 0; hq < HQ; ++hq) {
            const int hkv = hq / (HQ / HKV);
            std::vector<int> keys;
            for (int j = 0; j < seq; ++j) {
                bool ok = false;
                if (j < prefix) ok = (j + W > qpos);
                else ok = ((anc[m] >> (j - prefix)) & 1) != 0;
                if (ok) keys.push_back(j);
            }
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t i = 0; i < keys.size(); ++i) {
                const int j = keys[i];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<double>(bf16_to_f32(Q[(static_cast<size_t>(m) * HQ + hq) * D + d])) *
                           bf16_to_f32(K[(static_cast<size_t>(j) * HKV + hkv) * D + d]);
                }
                sc[i] = dot * scale;
                mx = std::max(mx, sc[i]);
            }
            double sum = 0.0;
            for (auto& v : sc) { v = std::exp(v - mx); sum += v; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t i = 0; i < keys.size(); ++i) {
                    acc += sc[i] * static_cast<double>(bf16_to_f32(V[(static_cast<size_t>(keys[i]) * HKV + hkv) * D + d]));
                }
                ref[(static_cast<size_t>(m) * HQ + hq) * D + d] = static_cast<float>(acc / sum);
            }
        }
    }
    auto dev = [](const void* d, size_t bytes) {
        void* p = nullptr; CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, d, bytes, hipMemcpyHostToDevice) == hipSuccess); return p;
    };
    int32_t seq_i = seq;
    void* dQ = dev(Q.data(), Q.size() * 2);
    void* dK = dev(K.data(), K.size() * 2);
    void* dV = dev(V.data(), V.size() * 2);
    void* dS = dev(&seq_i, 4);
    void* dDep = dev(dep, sizeof(dep));
    void* dAnc = dev(anc, sizeof(anc));
    void* dY = nullptr; CHECK(hipMalloc(&dY, Q.size() * 2) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tq = 0, tk = 0, tv = 0, ts = 0, td = 0, ta = 0;
    CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {M, HQ, D}), tq).is_ok());
    CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {KV_CAP, HKV, D}), tk).is_ok());
    CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {KV_CAP, HKV, D}), tv).is_ok());
    CHECK(gb.add_input("seq", TensorDesc::make_dense(DType::INT32, {1}), ts).is_ok());
    CHECK(gb.add_input("dep", TensorDesc::make_dense(DType::INT32, {M}), td).is_ok());
    CHECK(gb.add_input("anc", TensorDesc::make_dense(DType::INT32, {M}), ta).is_ok());
    AttrMap a;
    a.set("scale", static_cast<double>(0.0));
    a.set("sliding_window", static_cast<int64_t>(W));
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "sdpa_kv_tree", {tq, tk, tv, ts, td, ta}, 1, a, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "y").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[sdpa_kv_tree] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, dQ).is_ok()); CHECK(b.set_input(1, dK).is_ok()); CHECK(b.set_input(2, dV).is_ok());
    CHECK(b.set_input(3, dS).is_ok()); CHECK(b.set_input(4, dDep).is_ok()); CHECK(b.set_input(5, dAnc).is_ok());
    CHECK(b.set_output(0, dY).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<uint16_t> got(Q.size());
    CHECK(hipMemcpy(got.data(), dY, got.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
    double err2 = 0.0, den = 0.0, maxa = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = bf16_to_f32(got[i]);
        const double e = g - ref[i];
        err2 += e * e; den += ref[i] * ref[i];
        maxa = std::max(maxa, std::fabs(e));
    }
    const double rel = std::sqrt(err2) / (std::sqrt(den) + 1e-12);
    std::fprintf(stderr, "  [sdpa_kv_tree] relL2=%.6f max_abs=%.6f\n", rel, maxa);
    CHECK(rel < 0.01);
    (void)hipFree(dQ); (void)hipFree(dK); (void)hipFree(dV);
    (void)hipFree(dS); (void)hipFree(dDep); (void)hipFree(dAnc); (void)hipFree(dY);
}

} // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP device\n");
        return 0;
    }
    int dev = -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
            std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            dev = i;
            break;
        }
    }
    if (dev < 0) {
        std::printf("SKIP: no gfx1201 device\n");
        return 0;
    }
    CHECK(hipSetDevice(dev) == hipSuccess);
    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    run_dflash2_dconv_case(opset, kernels, stream, 5, 64, 16, 0);
    run_dflash2_dconv_case(opset, kernels, stream, 5, 64, 16, 1);
    run_dflash2_dconv_case(opset, kernels, stream, 1, 64, 16, 0);
    run_dflash2_dconv_case(opset, kernels, stream, 16, 256, 16, 0);
    run_dflash2_dconv_case(opset, kernels, stream, 16, 256, 16, 1);
    run_topk_case(opset, kernels, stream);
    run_top2_case(opset, kernels, stream);
    run_lattice_case(opset, kernels, stream);
    run_tree_case(opset, kernels, stream);
    run_commit_case(opset, kernels, stream);
    run_commit_path_case(opset, kernels, stream);
    run_shortconv_tree_case(opset, kernels, stream);
    run_gather_compact_case(opset, kernels, stream);
    run_sdpa_tree_case(opset, kernels, stream);

    (void)hipStreamDestroy(stream);
    kernels.unload_modules();
    TEST_MAIN_END();
}
