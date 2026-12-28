#include "loom/graph.hpp"
#include "loom/lfm3_vision.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

void* upload_bf16(const std::vector<uint16_t>& v) {
    void* p = nullptr;
    const size_t bytes = v.size() * sizeof(uint16_t);
    CHECK(hipMalloc(&p, bytes) == hipSuccess);
    CHECK(hipMemcpy(p, v.data(), bytes, hipMemcpyHostToDevice) == hipSuccess);
    return p;
}

void* upload_i32(const std::vector<int32_t>& v) {
    void* p = nullptr;
    const size_t bytes = v.size() * sizeof(int32_t);
    CHECK(hipMalloc(&p, bytes) == hipSuccess);
    CHECK(hipMemcpy(p, v.data(), bytes, hipMemcpyHostToDevice) == hipSuccess);
    return p;
}

std::vector<uint16_t> download_bf16(void* p, size_t n) {
    std::vector<uint16_t> out(n);
    CHECK(hipMemcpy(out.data(), p, n * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
    return out;
}

} // namespace

int main() {
    int ndev = 0, dev = -1;
    CHECK(hipGetDeviceCount(&ndev) == hipSuccess);
    for (int i = 0; i < ndev; ++i) {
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
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels));
    kernels.init_modules();
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. layernorm
    {
        const int M = 8, C = 1024;
        const float eps = 1e-6f;
        std::vector<uint16_t> x(M * C), w(C), b(C);
        for (auto& v : x) v = f32_to_bf16_rn(nd(rng));
        for (auto& v : w) v = f32_to_bf16_rn(0.5f + 0.5f * nd(rng));
        for (auto& v : b) v = f32_to_bf16_rn(0.1f * nd(rng));
        void* dx = upload_bf16(x);
        void* dw = upload_bf16(w);
        void* db = upload_bf16(b);
        void* dy = nullptr;
        CHECK(hipMalloc(&dy, M * C * 2u) == hipSuccess);

        const OpSchema* s = opset.resolve("core", "layernorm", 2);
        CHECK(s != nullptr);
        std::vector<TensorDesc> ins = {
            TensorDesc::make_dense(DType::BF16, {M, C}),
            TensorDesc::make_dense(DType::BF16, {C}),
            TensorDesc::make_dense(DType::BF16, {C}),
        };
        std::vector<TensorDesc> outs = {ins[0]};
        AttrMap attrs; attrs.set("eps", static_cast<double>(eps));
        KernelMatchQuery q{};
        q.op_id = s->id; q.arch = "gfx1201"; q.device = DeviceType::Hip;
        q.inputs = &ins; q.outputs = &outs; q.attrs = &attrs;
        const KernelEntry* ke = kernels.select(q);
        CHECK(ke != nullptr);
        if (ke->init_module) ke->init_module();
        void* bufs[4] = {dx, dw, db, dy};
        LaunchContext ctx{};
        ctx.inputs = ins.data(); ctx.num_inputs = 3;
        ctx.outputs = outs.data(); ctx.num_outputs = 1;
        ctx.attrs = &attrs; ctx.stream = stream;
        Status st = ke->launch(bufs, ctx);
        if (!st) std::printf("layernorm launch err: %s\n", st.message.c_str());
        CHECK(st);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        auto out = download_bf16(dy, M * C);
        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            double sum = 0.0, sq = 0.0;
            for (int c = 0; c < C; ++c) {
                double xv = bf16_to_f32(x[m * C + c]);
                sum += xv; sq += xv * xv;
            }
            double mean = sum / C;
            double var = std::max(0.0, sq / C - mean * mean);
            double inv = 1.0 / std::sqrt(var + eps);
            for (int c = 0; c < C; ++c) {
                float ref = static_cast<float>((bf16_to_f32(x[m * C + c]) - mean) * inv * bf16_to_f32(w[c]) + bf16_to_f32(b[c]));
                max_err = std::max(max_err, std::abs(bf16_to_f32(out[m * C + c]) - ref));
            }
        }
        std::printf("layernorm max_err=%.6f\n", max_err);
        CHECK(max_err < 0.05f);
        hipFree(dx); hipFree(dw); hipFree(db); hipFree(dy);
    }

    // 2. bias_gelu & bias_add
    {
        const int M = 4, C = 512;
        std::vector<uint16_t> x(M * C), b(C);
        for (auto& v : x) v = f32_to_bf16_rn(nd(rng) * 2.0f);
        for (auto& v : b) v = f32_to_bf16_rn(nd(rng) * 0.5f);
        void* dx = upload_bf16(x);
        void* db = upload_bf16(b);
        void* dy = nullptr;
        CHECK(hipMalloc(&dy, M * C * 2u) == hipSuccess);
        std::vector<TensorDesc> ins = {TensorDesc::make_dense(DType::BF16, {M, C}), TensorDesc::make_dense(DType::BF16, {C})};
        std::vector<TensorDesc> outs = {ins[0]};
        AttrMap attrs;
        LaunchContext ctx{};
        ctx.inputs = ins.data(); ctx.num_inputs = 2;
        ctx.outputs = outs.data(); ctx.num_outputs = 1;
        ctx.attrs = &attrs; ctx.stream = stream;
        void* bufs[3] = {dx, db, dy};

        const OpSchema* sg = opset.resolve("core", "bias_gelu", 2);
        KernelMatchQuery qg{};
        qg.op_id = sg->id; qg.arch = "gfx1201"; qg.device = DeviceType::Hip;
        qg.inputs = &ins; qg.outputs = &outs; qg.attrs = &attrs;
        const KernelEntry* keg = kernels.select(qg);
        CHECK(keg != nullptr);
        if (keg->init_module) keg->init_module();
        Status stg = keg->launch(bufs, ctx);
        if (!stg) std::printf("bias_gelu launch err: %s\n", stg.message.c_str());
        CHECK(stg);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        auto og = download_bf16(dy, M * C);
        float max_g = 0.0f;
        for (int i = 0; i < M * C; ++i) {
            float v = bf16_to_f32(x[i]) + bf16_to_f32(b[i % C]);
            float ref = 0.5f * v * (1.0f + std::erf(v * 0.70710678f));
            max_g = std::max(max_g, std::abs(bf16_to_f32(og[i]) - ref));
        }
        std::printf("bias_gelu max_err=%.6f\n", max_g);
        CHECK(max_g < 0.05f);

        const OpSchema* sa = opset.resolve("core", "bias_add", 2);
        KernelMatchQuery qa{};
        qa.op_id = sa->id; qa.arch = "gfx1201"; qa.device = DeviceType::Hip;
        qa.inputs = &ins; qa.outputs = &outs; qa.attrs = &attrs;
        const KernelEntry* kea = kernels.select(qa);
        CHECK(kea != nullptr);
        if (kea->init_module) kea->init_module();
        Status sta = kea->launch(bufs, ctx);
        if (!sta) std::printf("bias_add launch err: %s\n", sta.message.c_str());
        CHECK(sta);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        auto oa = download_bf16(dy, M * C);
        float max_a = 0.0f;
        for (int i = 0; i < M * C; ++i) {
            float ref = bf16_to_f32(x[i]) + bf16_to_f32(b[i % C]);
            max_a = std::max(max_a, std::abs(bf16_to_f32(oa[i]) - ref));
        }
        std::printf("bias_add max_err=%.6f\n", max_a);
        CHECK(max_a < 0.03f);
        hipFree(dx); hipFree(db); hipFree(dy);
    }

    // 3. lfm3_vision_conv2d (merge-block 2x2 order)
    {
        const int H = 4, W = 4, merge = 2, N = H * W, C = 64;
        std::vector<uint16_t> bg(N * C), cg(N * C), w(C * 9);
        for (auto& v : bg) v = f32_to_bf16_rn(nd(rng));
        for (auto& v : cg) v = f32_to_bf16_rn(nd(rng));
        for (auto& v : w) v = f32_to_bf16_rn(nd(rng) * 0.3f);
        void* dbg = upload_bf16(bg);
        void* dcg = upload_bf16(cg);
        void* dw = upload_bf16(w);
        void* dy = nullptr;
        CHECK(hipMalloc(&dy, N * C * 2u) == hipSuccess);

        const OpSchema* sc = opset.resolve("core", "lfm3_vision_conv2d", 2);
        std::vector<TensorDesc> ins = {
            TensorDesc::make_dense(DType::BF16, {N, C}),
            TensorDesc::make_dense(DType::BF16, {N, C}),
            TensorDesc::make_dense(DType::BF16, {C, 1, 3, 3}),
        };
        std::vector<TensorDesc> outs = {ins[0]};
        AttrMap attrs;
        attrs.set("height", static_cast<int64_t>(H));
        attrs.set("width", static_cast<int64_t>(W));
        attrs.set("merge_size", static_cast<int64_t>(merge));
        KernelMatchQuery qc{};
        qc.op_id = sc->id; qc.arch = "gfx1201"; qc.device = DeviceType::Hip;
        qc.inputs = &ins; qc.outputs = &outs; qc.attrs = &attrs;
        const KernelEntry* kec = kernels.select(qc);
        CHECK(kec != nullptr);
        if (kec->init_module) kec->init_module();
        void* bufs[4] = {dbg, dcg, dw, dy};
        LaunchContext ctx{};
        ctx.inputs = ins.data(); ctx.num_inputs = 3;
        ctx.outputs = outs.data(); ctx.num_outputs = 1;
        ctx.attrs = &attrs; ctx.stream = stream;
        Status stc = kec->launch(bufs, ctx);
        if (!stc) std::printf("lfm3_vision_conv2d launch err: %s\n", stc.message.c_str());
        CHECK(stc);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        auto oc = download_bf16(dy, N * C);

        const int wm = W / merge, mm = merge * merge;
        float max_c = 0.0f;
        for (int tok = 0; tok < N; ++tok) {
            int mh_w = tok / mm, rem = tok % mm;
            int sh = rem / merge, sw = rem % merge;
            int mh = mh_w / wm, mw = mh_w % wm;
            int py = mh * merge + sh, px = mw * merge + sw;
            for (int c = 0; c < C; ++c) {
                float acc = 0.0f;
                for (int ky = 0; ky < 3; ++ky) {
                    int sy = py + ky - 1;
                    for (int kx = 0; kx < 3; ++kx) {
                        int sx = px + kx - 1;
                        if (sy >= 0 && sy < H && sx >= 0 && sx < W) {
                            int src = ((sy / merge) * wm + (sx / merge)) * mm + (sy % merge) * merge + (sx % merge);
                            acc += bf16_to_f32(bg[src * C + c]) * bf16_to_f32(w[c * 9 + ky * 3 + kx]);
                        }
                    }
                }
                float ref = bf16_to_f32(cg[tok * C + c]) * acc;
                max_c = std::max(max_c, std::abs(bf16_to_f32(oc[tok * C + c]) - ref));
            }
        }
        std::printf("lfm3_vision_conv2d max_err=%.6f\n", max_c);
        CHECK(max_c < 0.05f);
        hipFree(dbg); hipFree(dcg); hipFree(dw); hipFree(dy);
    }

    // 4. Full 14-layer graph execution on real LFM3-Omni .vloom (if present).
    const std::string vpath = R"(G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.vloom)";
    std::error_code ec;
    if (std::filesystem::exists(vpath, ec) && !ec) {
        LoomContainer vloom;
        CHECK(LoomContainer::open_and_load_file(vpath, vloom));
        Lfm3VisionConfig vcfg;
        CHECK(Lfm3VisionConfig::from_loom(vloom, vcfg));
        const int H = 4, W = 4, N = H * W;
        const int D = static_cast<int>(vcfg.hidden_size / vcfg.num_attention_heads);
        const int pdim = static_cast<int>(vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size);
        std::vector<uint16_t> pix(static_cast<size_t>(N) * pdim);
        for (auto& v : pix) v = f32_to_bf16_rn(nd(rng) * 0.5f);
        std::vector<int32_t> pos(N);
        for (int i = 0; i < N; ++i) pos[i] = i;
        std::vector<uint16_t> cs, sn;
        build_lfm3_vision_axial_rope_bf16(H, W, static_cast<int>(vcfg.spatial_merge_size), D, vcfg.rope_theta, cs, sn);

        void* dpix = upload_bf16(pix);
        void* dpos = upload_i32(pos);
        void* dcos = upload_bf16(cs);
        void* dsin = upload_bf16(sn);

        Graph g;
        std::vector<VisionInputBind> binds;
        CHECK(build_lfm3_vision_graph(opset, vcfg, vloom, &vloom, H, W, dpix, dpos, dcos, dsin, g, binds));

        std::vector<uint32_t> in_idx;
        std::vector<void*> in_ptrs;
        for (const auto& b : binds) {
            in_idx.push_back(b.input_index);
            in_ptrs.push_back(b.device_ptr);
        }
        std::printf("lfm3_vision graph built: nodes=%zu inputs=%zu\n", g.nodes.size(), binds.size());
        CHECK(g.nodes.size() > 100u);

        hipFree(dpix); hipFree(dpos); hipFree(dcos); hipFree(dsin);

        // 5. Optional PyTorch parity check (set LOOM_VISION_PARITY_DIR=<scratch>).
        if (const char* pdir = std::getenv("LOOM_VISION_PARITY_DIR"); pdir && pdir[0]) {
            auto read_bin = [](const std::string& p) -> std::vector<uint8_t> {
                std::ifstream ifs(p, std::ios::binary | std::ios::ate);
                if (!ifs) return {};
                const auto sz = static_cast<size_t>(ifs.tellg());
                ifs.seekg(0, std::ios::beg);
                std::vector<uint8_t> buf(sz);
                ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
                return buf;
            };
            const std::string base(pdir);
            auto ref_pix_bytes = read_bin(base + "/parity_split_256_pix_bf16.bin");
            auto ref_emb_bytes = read_bin(base + "/parity_split_256_ref_f32.bin");
            auto png_bytes = read_bin(base + "/parity_split_256.png");
            if (!ref_pix_bytes.empty() && !ref_emb_bytes.empty() && !png_bytes.empty()) {
                const int pH = 16, pW = 16, pN = pH * pW;
                const int pOutN = pN / static_cast<int>(vcfg.downsample_factor * vcfg.downsample_factor);
                const int pOutH = static_cast<int>(vcfg.text_hidden_size);
                const size_t n_out = static_cast<size_t>(pOutN) * static_cast<size_t>(pOutH);
                CHECK(ref_emb_bytes.size() == n_out * sizeof(float));
                const float* ref_emb = reinterpret_cast<const float*>(ref_emb_bytes.data());
                const uint16_t* ref_pix = reinterpret_cast<const uint16_t*>(ref_pix_bytes.data());

                auto report_cmp = [&](const char* label, const std::vector<uint16_t>& got_bf16) {
                    double max_abs = 0.0, sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0, sq_err = 0.0;
                    for (size_t i = 0; i < n_out; ++i) {
                        const double a = bf16_to_f32(got_bf16[i]);
                        const double b = ref_emb[i];
                        const double d = std::abs(a - b);
                        if (d > max_abs) max_abs = d;
                        sum_abs += d;
                        sq_err += d * d;
                        dot += a * b;
                        na += a * a;
                        nb += b * b;
                    }
                    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
                    const double rel_l2 = std::sqrt(sq_err) / (std::sqrt(nb) + 1e-30);
                    std::printf("[parity:%s] max_abs=%.6f mean_abs=%.6f rel_l2=%.6f cos=%.8f norm_got=%.4f norm_ref=%.4f\n",
                                label, max_abs, sum_abs / static_cast<double>(n_out), rel_l2, cos_sim,
                                std::sqrt(na), std::sqrt(nb));
                };

                // 5a. Preprocessing parity (WIC decode + resize + patchify vs PyTorch).
                int dec_w = 0, dec_h = 0;
                std::vector<uint8_t> rgb;
                CHECK(decode_image_rgb(png_bytes.data(), png_bytes.size(), dec_w, dec_h, rgb));
                int gh = 0, gw = 0;
                std::vector<uint16_t> got_pix;
                CHECK(preprocess_lfm3_image_bf16(rgb.data(), dec_w, dec_h, vcfg, 65536, 524288, gh, gw, got_pix));
                CHECK(gh == pH && gw == pW);
                CHECK(got_pix.size() * 2u == ref_pix_bytes.size());
                size_t pix_diff = 0;
                float pix_max = 0.0f;
                for (size_t i = 0; i < got_pix.size(); ++i) {
                    if (got_pix[i] != ref_pix[i]) {
                        ++pix_diff;
                        pix_max = std::max(pix_max, std::abs(bf16_to_f32(got_pix[i]) - bf16_to_f32(ref_pix[i])));
                    }
                }
                std::printf("[parity:preprocess] grid=%dx%d diffs=%zu/%zu max_abs=%.6f\n",
                            gh, gw, pix_diff, got_pix.size(), pix_max);

                // 5b. Tower-only parity (exact PyTorch pixel_values -> Loom graph).
                std::vector<uint16_t> ref_pix_vec(ref_pix, ref_pix + ref_pix_bytes.size() / 2u);
                std::vector<int32_t> pos2(pN);
                for (int i = 0; i < pN; ++i) pos2[i] = i;
                std::vector<uint16_t> cs2, sn2;
                build_lfm3_vision_axial_rope_bf16(pH, pW, static_cast<int>(vcfg.spatial_merge_size), D, vcfg.rope_theta, cs2, sn2);
                void* dp2 = upload_bf16(ref_pix_vec);
                void* dpos2 = upload_i32(pos2);
                void* dcs2 = upload_bf16(cs2);
                void* dsn2 = upload_bf16(sn2);
                Graph pg;
                std::vector<VisionInputBind> pbinds;
                CHECK(build_lfm3_vision_graph(opset, vcfg, vloom, &vloom, pH, pW, dp2, dpos2, dcs2, dsn2, pg, pbinds));
                CompileOptions popts;
                popts.device = DeviceType::Hip;
                popts.target_arch = "gfx1201";
                popts.enable_hip_graph = false;
                Executable pexec;
                CHECK(Executable::compile(pg, opset, kernels, popts, pexec));
                Bindings pb(pexec);
                for (const auto& b : pbinds) CHECK(pb.set_input(b.input_index, b.device_ptr));
                void* d_out = nullptr;
                CHECK(hipMalloc(&d_out, n_out * sizeof(uint16_t)) == hipSuccess);
                CHECK(pb.set_output(0u, d_out));
                CHECK(pexec.run(pb, stream));
                CHECK(hipStreamSynchronize(stream) == hipSuccess);
                auto got_tower = download_bf16(d_out, n_out);
                report_cmp("tower_only", got_tower);
                hipFree(d_out); hipFree(dp2); hipFree(dpos2); hipFree(dcs2); hipFree(dsn2);

                // 5c. Full runner E2E parity (PNG bytes -> Loom Lfm3VisionRunner).
                const std::string tpath = R"(G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.loom)";
                LoomContainer tloom;
                if (LoomContainer::open_and_load_file(tpath, tloom).is_ok()) {
                    Lfm3VisionRunner runner;
                    CHECK(runner.load(vpath, tloom, opset, kernels, "gfx1201", dev));
                    std::vector<uint16_t> got_e2e;
                    int ntok = 0;
                    CHECK(runner.encode_image_bytes(png_bytes.data(), png_bytes.size(), got_e2e, ntok));
                    CHECK(ntok == pOutN);
                    report_cmp("e2e_png", got_e2e);
                }
            }
        }
    }

    hipStreamDestroy(stream);
    TEST_MAIN_END();
}
