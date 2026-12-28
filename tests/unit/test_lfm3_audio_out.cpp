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

    TEST_MAIN_END();
}
