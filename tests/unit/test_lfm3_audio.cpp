#include "loom/graph.hpp"
#include "loom/lfm3_audio.hpp"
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

    std::mt19937 rng(7u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. lfm3_audio_shortconv (L=3 causal gated depthwise conv)
    {
        const int M = 19, C = 128;
        std::vector<uint16_t> bcx(M * 3 * C), w(C * 3);
        for (auto& v : bcx) v = f32_to_bf16_rn(nd(rng) * 0.7f);
        for (auto& v : w) v = f32_to_bf16_rn(nd(rng) * 0.5f);
        void* dbcx = upload_bf16(bcx);
        void* dw = upload_bf16(w);
        void* dy = nullptr;
        CHECK(hipMalloc(&dy, M * C * 2u) == hipSuccess);

        const OpSchema* sc = opset.resolve("core", "lfm3_audio_shortconv", 2);
        CHECK(sc != nullptr);
        std::vector<TensorDesc> ins = {
            TensorDesc::make_dense(DType::BF16, {M, 3 * C}),
            TensorDesc::make_dense(DType::BF16, {C, 1, 3}),
        };
        std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, C})};
        AttrMap attrs;
        KernelMatchQuery q{};
        q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip;
        q.inputs = &ins; q.outputs = &outs; q.attrs = &attrs;
        const KernelEntry* ke = kernels.select(q);
        CHECK(ke != nullptr);
        if (ke->init_module) ke->init_module();
        void* bufs[3] = {dbcx, dw, dy};
        LaunchContext ctx{};
        ctx.inputs = ins.data(); ctx.num_inputs = 2;
        ctx.outputs = outs.data(); ctx.num_outputs = 1;
        ctx.attrs = &attrs; ctx.stream = stream;
        CHECK(ke->launch(bufs, ctx));
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        auto out = download_bf16(dy, M * C);
        float max_err = 0.0f;
        for (int c = 0; c < C; ++c) {
            float g0 = 0.0f, g1 = 0.0f;
            float w0 = bf16_to_f32(w[c * 3 + 0]);
            float w1 = bf16_to_f32(w[c * 3 + 1]);
            float w2 = bf16_to_f32(w[c * 3 + 2]);
            for (int m = 0; m < M; ++m) {
                float bv = bf16_to_f32(bcx[m * 3 * C + c]);
                float cv = bf16_to_f32(bcx[m * 3 * C + C + c]);
                float xv = bf16_to_f32(bcx[m * 3 * C + 2 * C + c]);
                float g = bv * xv;
                float ref = cv * (g0 * w0 + g1 * w1 + g * w2);
                max_err = std::max(max_err, std::abs(bf16_to_f32(out[m * C + c]) - ref));
                g0 = g1; g1 = g;
            }
        }
        std::printf("lfm3_audio_shortconv max_err=%.6f\n", max_err);
        CHECK(max_err < 0.03f);
        (void)hipFree(dbcx); (void)hipFree(dw); (void)hipFree(dy);
    }

    // 2. lfm3_audio_sdpa (D=96, HQ=8, HKV=4, sliding_window=8)
    {
        const int M = 24, HQ = 8, HKV = 4, D = 96, SW = 8;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<uint16_t> q(M * HQ * D), k(M * HKV * D), v(M * HKV * D);
        for (auto& x : q) x = f32_to_bf16_rn(nd(rng) * 0.5f);
        for (auto& x : k) x = f32_to_bf16_rn(nd(rng) * 0.5f);
        for (auto& x : v) x = f32_to_bf16_rn(nd(rng) * 0.5f);
        void* dq = upload_bf16(q);
        void* dk = upload_bf16(k);
        void* dv = upload_bf16(v);
        void* dy = nullptr;
        CHECK(hipMalloc(&dy, M * HQ * D * 2u) == hipSuccess);

        const OpSchema* sc = opset.resolve("core", "lfm3_audio_sdpa", 2);
        CHECK(sc != nullptr);
        std::vector<TensorDesc> ins = {
            TensorDesc::make_dense(DType::BF16, {M, HQ, D}),
            TensorDesc::make_dense(DType::BF16, {M, HKV, D}),
            TensorDesc::make_dense(DType::BF16, {M, HKV, D}),
        };
        std::vector<TensorDesc> outs = {ins[0]};
        AttrMap attrs;
        attrs.set("scale", static_cast<double>(scale));
        attrs.set("sliding_window", static_cast<int64_t>(SW));
        KernelMatchQuery mq{};
        mq.op_id = sc->id; mq.arch = "gfx1201"; mq.device = DeviceType::Hip;
        mq.inputs = &ins; mq.outputs = &outs; mq.attrs = &attrs;
        const KernelEntry* ke = kernels.select(mq);
        CHECK(ke != nullptr);
        if (ke->init_module) ke->init_module();
        void* bufs[4] = {dq, dk, dv, dy};
        LaunchContext ctx{};
        ctx.inputs = ins.data(); ctx.num_inputs = 3;
        ctx.outputs = outs.data(); ctx.num_outputs = 1;
        ctx.attrs = &attrs; ctx.stream = stream;
        CHECK(ke->launch(bufs, ctx));
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        auto out = download_bf16(dy, M * HQ * D);
        float max_err = 0.0f;
        const int grp = HQ / HKV;
        for (int m = 0; m < M; ++m) {
            const int lo = std::max(0, m - SW + 1);
            for (int hq = 0; hq < HQ; ++hq) {
                const int hkv = hq / grp;
                std::vector<float> scs;
                float mx = -1e30f;
                for (int j = lo; j <= m; ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += bf16_to_f32(q[(m * HQ + hq) * D + d]) * bf16_to_f32(k[(j * HKV + hkv) * D + d]);
                    }
                    dot *= scale;
                    scs.push_back(dot);
                    mx = std::max(mx, dot);
                }
                float denom = 0.0f;
                for (float& s : scs) { s = std::exp(s - mx); denom += s; }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int j = lo; j <= m; ++j) {
                        acc += (scs[static_cast<size_t>(j - lo)] / denom) * bf16_to_f32(v[(j * HKV + hkv) * D + d]);
                    }
                    max_err = std::max(max_err, std::abs(bf16_to_f32(out[(m * HQ + hq) * D + d]) - acc));
                }
            }
        }
        std::printf("lfm3_audio_sdpa max_err=%.6f\n", max_err);
        CHECK(max_err < 0.02f);
        (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(dy);
    }

    // 3. Optional full E2E PyTorch parity check against real LFM3-Omni .aloom
    const std::string apath = R"(G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.aloom)";
    const std::string tpath = R"(G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.loom)";
    const char* pdir = std::getenv("LOOM_AUDIO_PARITY_DIR");
    std::error_code ec;
    if (pdir && pdir[0] && std::filesystem::exists(apath, ec) && !ec &&
        std::filesystem::exists(tpath, ec) && !ec) {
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
        auto wav_bytes = read_bin(base + "/parity_audio.wav");
        auto ref_mel_bytes = read_bin(base + "/parity_audio_mel_f32.bin");
        auto ref_emb_bytes = read_bin(base + "/parity_audio_ref_f32.bin");
        if (!wav_bytes.empty() && !ref_mel_bytes.empty() && !ref_emb_bytes.empty()) {
            LoomContainer tloom;
            CHECK(LoomContainer::open_and_load_file(tpath, tloom));
            Lfm3AudioRunner runner;
            CHECK(runner.load(apath, tloom, opset, kernels, "gfx1201", dev));

            // 3a. Log-mel parity
            std::vector<float> pcm;
            CHECK(decode_wav_mono_16k(wav_bytes.data(), wav_bytes.size(), pcm));
            std::vector<float> mel;
            int n_frames = 0;
            CHECK(compute_lfm3_log_mel(pcm.data(), pcm.size(), runner.config(), mel, n_frames));
            const float* ref_mel = reinterpret_cast<const float*>(ref_mel_bytes.data());
            CHECK(mel.size() * sizeof(float) == ref_mel_bytes.size());
            double mel_max = 0.0, mel_sum = 0.0;
            for (size_t i = 0; i < mel.size(); ++i) {
                const double d = std::abs(static_cast<double>(mel[i]) - static_cast<double>(ref_mel[i]));
                mel_max = std::max(mel_max, d);
                mel_sum += d;
            }
            std::printf("[parity:mel] frames=%d max_abs=%.6f mean_abs=%.6f\n",
                        n_frames, mel_max, mel_sum / static_cast<double>(mel.size()));

            // 3b. Full audio encoder + projector E2E parity
            std::vector<uint16_t> got_emb;
            int n_tok = 0;
            Status est = runner.encode_wav_bytes(wav_bytes.data(), wav_bytes.size(), got_emb, n_tok);
            if (!est) std::printf("encode_wav_bytes err: %s\n", est.message.c_str());
            CHECK(est);
            const float* ref_emb = reinterpret_cast<const float*>(ref_emb_bytes.data());
            const size_t n_out = static_cast<size_t>(n_tok) * static_cast<size_t>(runner.config().text_hidden_size);
            CHECK(n_out * sizeof(float) == ref_emb_bytes.size());
            double max_abs = 0.0, sum_abs = 0.0, sq_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < n_out; ++i) {
                const double a = bf16_to_f32(got_emb[i]);
                const double b = ref_emb[i];
                const double d = std::abs(a - b);
                max_abs = std::max(max_abs, d);
                sum_abs += d;
                sq_err += d * d;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
            const double rel_l2 = std::sqrt(sq_err) / (std::sqrt(nb) + 1e-30);
            std::printf("[parity:audio_e2e] tokens=%d max_abs=%.6f mean_abs=%.6f rel_l2=%.6f cos=%.8f norm_got=%.4f norm_ref=%.4f\n",
                        n_tok, max_abs, sum_abs / static_cast<double>(n_out), rel_l2, cos_sim,
                        std::sqrt(na), std::sqrt(nb));
        }
    }

    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}
