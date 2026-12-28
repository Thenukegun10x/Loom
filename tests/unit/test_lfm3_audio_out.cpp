#include "loom/lfm3_audio_out.hpp"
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
#include <string>
#include <vector>

using namespace loom;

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

    const std::string apath = R"(G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.aloom)";
    std::error_code ec;
    if (!std::filesystem::exists(apath, ec) || ec) {
        std::printf("SKIP: no lfm3-omni-2b.aloom\n");
        return 0;
    }

    LoomContainer aloom;
    CHECK(LoomContainer::open_and_load_file(apath, aloom));
    Lfm3AudioOutputRunner out_runner;
    Status ist = out_runner.init(aloom, opset, kernels, "gfx1201", dev);
    if (!ist) std::printf("init err: %s\n", ist.message.c_str());
    CHECK(ist);

    // 1. Depth decoder smoke test (sample 1 frame from synthetic BF16 hidden state).
    std::vector<uint16_t> h(2048, 0x3C00u);  // ~0.5 in BF16? Actually 0x3F00 is 0.5
    for (auto& v : h) v = 0x3F00u;
    std::vector<int32_t> codes;
    Status sst = out_runner.sample_frame(h.data(), codes, true);
    if (!sst) std::printf("sample_frame err: %s\n", sst.message.c_str());
    CHECK(sst);
    CHECK(codes.size() == 12u);
    std::printf("depth sample_frame codes:");
    for (int c : codes) std::printf(" %d", c);
    std::printf("\n");

    // 2. Codebook embedding lookup smoke test.
    std::vector<uint16_t> emb;
    CHECK(out_runner.embed_frame_codes(codes.data(), emb));
    CHECK(emb.size() == 2048u);

    // 3. LiquidCodec decode 2 frames to 24 kHz WAV.
    std::vector<int32_t> two_frames;
    two_frames.insert(two_frames.end(), codes.begin(), codes.end());
    two_frames.insert(two_frames.end(), codes.begin(), codes.end());
    std::vector<float> pcm;
    Status dst = out_runner.decode_codes_to_pcm(two_frames.data(), 2, pcm);
    if (!dst) std::printf("decode_codes_to_pcm err: %s\n", dst.message.c_str());
    CHECK(dst);
    double rms = 0.0;
    float mx = 0.0f;
    for (float s : pcm) { rms += s * s; mx = std::max(mx, std::abs(s)); }
    rms = pcm.empty() ? 0.0 : std::sqrt(rms / static_cast<double>(pcm.size()));
    std::printf("codec decoded samples=%zu rms=%.5f max=%.5f\n", pcm.size(), rms, mx);
    CHECK(pcm.size() > 1920u);

    auto wav = encode_wav_pcm16(pcm.data(), pcm.size(), 24000);
    CHECK(wav.size() == 44u + pcm.size() * 2u);

    // 4. Optional PyTorch parity check (LOOM_AUDIO_OUT_PARITY_DIR=<scratch>).
    if (const char* pdir = std::getenv("LOOM_AUDIO_OUT_PARITY_DIR"); pdir && pdir[0]) {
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
        auto hb = read_bin(base + "/ao_h_bf16.bin");
        auto lb = read_bin(base + "/ao_depth_logits_f32.bin");
        auto cb = read_bin(base + "/ao_codes_i32.bin");
        auto pb = read_bin(base + "/ao_codec_pcm_f32.bin");
        if (!hb.empty() && !lb.empty() && !cb.empty() && !pb.empty()) {
            const uint16_t* hptr = reinterpret_cast<const uint16_t*>(hb.data());
            std::vector<int32_t> zcodes(12, 0);
            std::vector<uint8_t> all_m(12, 1u);
            std::vector<float> got_l;
            CHECK(out_runner.depth_forward(hptr, zcodes.data(), all_m.data(), got_l));
            const float* ref_l = reinterpret_cast<const float*>(lb.data());
            double max_a = 0.0, sum_a = 0.0, sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < got_l.size(); ++i) {
                double a = got_l[i], b = ref_l[i], d = std::abs(a - b);
                max_a = std::max(max_a, d); sum_a += d; sq += d * d;
                dot += a * b; na += a * a; nb += b * b;
            }
            std::printf("[parity:depth_logits] max_abs=%.6f mean_abs=%.6f rel_l2=%.6f cos=%.8f\n",
                        max_a, sum_a / got_l.size(), std::sqrt(sq) / (std::sqrt(nb) + 1e-30),
                        dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30));

            const int32_t* cptr = reinterpret_cast<const int32_t*>(cb.data());
            std::vector<float> got_p;
            CHECK(out_runner.decode_codes_to_pcm(cptr, 4, got_p));
            const float* ref_p = reinterpret_cast<const float*>(pb.data());
            CHECK(got_p.size() * 4u == pb.size());
            double pmax = 0.0, psum = 0.0, psq = 0.0, pdot = 0.0, pna = 0.0, pnb = 0.0;
            for (size_t i = 320; i + 320 < got_p.size(); ++i) {
                double a = got_p[i], b = ref_p[i], d = std::abs(a - b);
                pmax = std::max(pmax, d); psum += d; psq += d * d;
                pdot += a * b; pna += a * a; pnb += b * b;
            }
            const size_t n_int = got_p.size() - 640u;
            std::printf("[parity:codec_pcm_interior] len=%zu max_abs=%.6f mean_abs=%.6f rel_l2=%.6f cos=%.8f rms_got=%.5f rms_ref=%.5f\n",
                        n_int, pmax, psum / n_int, std::sqrt(psq) / (std::sqrt(pnb) + 1e-30),
                        pdot / (std::sqrt(pna) * std::sqrt(pnb) + 1e-30),
                        std::sqrt(pna / n_int), std::sqrt(pnb / n_int));
        }
    }

    TEST_MAIN_END();
}
