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
    for (int r = 0; r < rows; ++r) {
        std::vector<std::pair<float, int>> vals;
        for (int v = 0; v < V; ++v) {
            vals.push_back({bf16_to_f32(logits[static_cast<size_t>(r + start_row) * V + v]), v});
        }
        std::sort(vals.begin(), vals.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        for (int k = 0; k < 16; ++k) {
            ref_u[static_cast<size_t>(r) * 16 + k] = vals[static_cast<size_t>(k)].first;
            ref_c[static_cast<size_t>(r) * 16 + k] = vals[static_cast<size_t>(k)].second;
        }
    }
    void* d_lg = nullptr; void* d_c = nullptr; void* d_u = nullptr;
    CHECK(hipMalloc(&d_lg, logits.size() * 2) == hipSuccess);
    CHECK(hipMemcpy(d_lg, logits.data(), logits.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&d_c, ref_c.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&d_u, ref_u.size() * 4) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0;
    CHECK(gb.add_input("logits", TensorDesc::make_dense(DType::BF16, {M, V}), tx).is_ok());
    AttrMap a; a.set("start_row", static_cast<int64_t>(start_row)); a.set("top_k", static_cast<int64_t>(16));
    std::vector<uint32_t> out;
    CHECK(gb.add_node("core", "dflash2_topk", {tx}, 2, a, {}, out).is_ok());
    CHECK(gb.mark_output(out[0], "cand").is_ok());
    CHECK(gb.mark_output(out[1], "unary").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[dflash2_topk] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex); CHECK(b.set_input(0, d_lg).is_ok());
    CHECK(b.set_output(0, d_c).is_ok()); CHECK(b.set_output(1, d_u).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<int32_t> gc(ref_c.size()); std::vector<float> gu(ref_u.size());
    CHECK(hipMemcpy(gc.data(), d_c, gc.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gu.data(), d_u, gu.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    int mism = 0; float maxdiff = 0.0f;
    for (size_t i = 0; i < ref_c.size(); ++i) {
        if (gc[i] != ref_c[i]) ++mism;
        maxdiff = std::max(maxdiff, std::fabs(gu[i] - ref_u[i]));
    }
    std::fprintf(stderr, "  [dflash2_topk] mismatches=%d max_diff=%.7f\n", mism, maxdiff);
    CHECK(mism == 0); CHECK(maxdiff < 1e-5f);
    (void)hipFree(d_lg); (void)hipFree(d_c); (void)hipFree(d_u);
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
    std::vector<float> ref(static_cast<size_t>(rows) * 256, 0.0f);
    for (int t = 0; t < rows; ++t) {
        for (int p = 0; p < 16; ++p) {
            if (t == 0 && p != 0) continue;
            const int pred = (t == 0) ? anchor : cand[static_cast<size_t>(t - 1) * 16 + p];
            double dot = 0.0;
            for (int r = 0; r < R; ++r) {
                dot += static_cast<double>(bf16_to_f32(P[static_cast<size_t>(pred) * R + r])) *
                       bf16_to_f32(HP[static_cast<size_t>(t + start_row) * R + r]);
            }
            for (int cc = 0; cc < 16; ++cc) {
                const int succ = cand[static_cast<size_t>(t) * 16 + cc];
                double d2 = 0.0;
                for (int r = 0; r < R; ++r) {
                    const double a = static_cast<double>(bf16_to_f32(P[static_cast<size_t>(pred) * R + r])) *
                                     bf16_to_f32(HP[static_cast<size_t>(t + start_row) * R + r]);
                    d2 += a * bf16_to_f32(S[static_cast<size_t>(succ) * R + r]);
                }
                ref[(static_cast<size_t>(t) * 16 + p) * 16 + cc] =
                    static_cast<float>(d2) + unary[static_cast<size_t>(t) * 16 + cc];
            }
        }
    }
    auto dev = [](const std::vector<uint16_t>& v) {
        void* p = nullptr; CHECK(hipMalloc(&p, v.size() * 2) == hipSuccess);
        CHECK(hipMemcpy(p, v.data(), v.size() * 2, hipMemcpyHostToDevice) == hipSuccess); return p;
    };
    void* dP = dev(P); void* dS = dev(S); void* dHP = dev(HP);
    void* dC = nullptr; void* dU = nullptr; void* dA = nullptr; void* dO = nullptr;
    CHECK(hipMalloc(&dC, cand.size() * 4) == hipSuccess);
    CHECK(hipMemcpy(dC, cand.data(), cand.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dU, unary.size() * 4) == hipSuccess);
    CHECK(hipMemcpy(dU, unary.data(), unary.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dA, 4) == hipSuccess);
    CHECK(hipMemcpy(dA, &anchor, 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dO, ref.size() * 4) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tP = 0, tS = 0, tHP = 0, tC = 0, tU = 0, tA = 0;
    CHECK(gb.add_input("p", TensorDesc::make_dense(DType::BF16, {V, R}), tP).is_ok());
    CHECK(gb.add_input("s", TensorDesc::make_dense(DType::BF16, {V, R}), tS).is_ok());
    CHECK(gb.add_input("hp", TensorDesc::make_dense(DType::BF16, {M, R}), tHP).is_ok());
    CHECK(gb.add_input("cand", TensorDesc::make_dense(DType::INT32, {rows, 16}), tC).is_ok());
    CHECK(gb.add_input("unary", TensorDesc::make_dense(DType::FP32, {rows, 16}), tU).is_ok());
    CHECK(gb.add_input("anchor", TensorDesc::make_dense(DType::INT32, {1}), tA).is_ok());
    AttrMap a; a.set("start_row", static_cast<int64_t>(start_row));
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "dflash2_lattice", {tP, tS, tHP, tC, tU, tA}, 1, a, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "scores").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[dflash2_lattice] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, dP).is_ok()); CHECK(b.set_input(1, dS).is_ok()); CHECK(b.set_input(2, dHP).is_ok());
    CHECK(b.set_input(3, dC).is_ok()); CHECK(b.set_input(4, dU).is_ok()); CHECK(b.set_input(5, dA).is_ok());
    CHECK(b.set_output(0, dO).is_ok());
    CHECK(ex.run(b, stream).is_ok()); CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<float> got(ref.size());
    CHECK(hipMemcpy(got.data(), dO, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    double err2 = 0.0, den = 0.0, maxa = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = got[i] - ref[i];
        err2 += e * e; den += static_cast<double>(ref[i]) * ref[i];
        maxa = std::max(maxa, std::fabs(e));
    }
    const double rel = std::sqrt(err2) / (std::sqrt(den) + 1e-12);
    std::fprintf(stderr, "  [dflash2_lattice] relL2=%.6f max_abs=%.6f\n", rel, maxa);
    CHECK(rel < 0.002);
    (void)hipFree(dP); (void)hipFree(dS); (void)hipFree(dHP);
    (void)hipFree(dC); (void)hipFree(dU); (void)hipFree(dA); (void)hipFree(dO);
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
    int32_t cnt = n; void* dN = nullptr; void* dO = nullptr;
    CHECK(hipMalloc(&dN, 4) == hipSuccess);
    CHECK(hipMemcpy(dN, &cnt, 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dO, ref.size() * 2) == hipSuccess);
    GraphBuilder gb(opset, "core", 2);
    uint32_t tB = 0, tG = 0, tN = 0;
    CHECK(gb.add_input("b", TensorDesc::make_dense(DType::BF16, {6, H}), tB).is_ok());
    CHECK(gb.add_input("g", TensorDesc::make_dense(DType::BF16, {M, H}), tG).is_ok());
    CHECK(gb.add_input("n", TensorDesc::make_dense(DType::INT32, {1}), tN).is_ok());
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "lfm3_shortconv_commit", {tB, tG, tN}, 1, AttrMap{}, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "state").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable ex; Status st = Executable::compile(g, opset, kernels, opts, ex);
    if (!st) std::fprintf(stderr, "[lfm3_shortconv_commit] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings b(ex);
    CHECK(b.set_input(0, dB).is_ok()); CHECK(b.set_input(1, dG).is_ok()); CHECK(b.set_input(2, dN).is_ok());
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
    run_commit_case(opset, kernels, stream);

    (void)hipStreamDestroy(stream);
    kernels.unload_modules();
    TEST_MAIN_END();
}
