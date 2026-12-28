#pragma once

#include "loom/graph.hpp"
#include "loom/loom_container.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace loom {

struct Lfm3AudioOutConfig {
    int64_t num_codebooks = 12;
    int64_t codebook_size = 2017;
    int64_t audio_eos_code = 2016;
    int64_t text_hidden_size = 2048;

    // Depth decoder (3-layer bidirectional LFM3 over 12 codebook slots).
    int64_t depth_hidden_size = 1024;
    int64_t depth_intermediate_size = 2816;
    int64_t depth_num_layers = 3;
    int64_t depth_num_heads = 32;
    int64_t depth_num_kv_heads = 8;
    double depth_norm_eps = 1e-5;
    double depth_rope_theta = 1000000.0;

    // LiquidCodec decoder (8-layer causal LFM3 with sliding window).
    int64_t codec_sample_rate = 24000;
    int64_t codec_frame_samples = 1920;
    int64_t codec_frame_stack = 6;
    int64_t codec_n_fft = 1280;
    int64_t codec_hop_length = 320;
    int64_t codec_win_length = 1280;
    int64_t codec_sliding_window = 30;
    int64_t codec_hidden_size = 512;
    int64_t codec_intermediate_size = 2304;
    int64_t codec_num_layers = 8;
    int64_t codec_num_heads = 8;
    int64_t codec_num_kv_heads = 2;
    int64_t codec_conv_kernel = 7;
    double codec_norm_eps = 1e-5;
    double codec_rope_theta = 1000000.0;
    std::vector<uint8_t> codec_layer_is_attn;  // 0=conv, 1=full_attention

    static Status from_loom(const LoomContainer& aloom, Lfm3AudioOutConfig& out);
};

// Encodes mono float32 PCM samples [-1, 1] into a 16-bit PCM RIFF/WAVE buffer.
std::vector<uint8_t> encode_wav_pcm16(const float* pcm, size_t num_samples, int sample_rate);

class Lfm3AudioOutputRunner {
public:
    Lfm3AudioOutputRunner() = default;
    ~Lfm3AudioOutputRunner();
    Lfm3AudioOutputRunner(const Lfm3AudioOutputRunner&) = delete;
    Lfm3AudioOutputRunner& operator=(const Lfm3AudioOutputRunner&) = delete;

    // Borrows an already-loaded .aloom container (owned by Lfm3AudioRunner or caller).
    Status init(const LoomContainer& aloom,
                const OpsetRegistry& opset,
                const KernelRegistry& kernels,
                const std::string& target_arch,
                int device_index);

    bool is_ready() const { return ready_; }
    const Lfm3AudioOutConfig& config() const { return cfg_; }

    // Runs one forward pass of the 3-layer bidirectional depth decoder.
    // h_last_bf16: [text_hidden_size] BF16 (host)
    // codes:       [12] int32
    // masked:      [12] uint8 (1=masked, 0=revealed)
    // out_logits:  [12 * codebook_size] float32 (host)
    Status depth_forward(
        const uint16_t* h_last_bf16,
        const int32_t* codes,
        const uint8_t* masked,
        std::vector<float>& out_logits);

    // Runs the 3-pass MaskGIT schedule [4, 4, 4] to sample one audio frame (12 codes).
    Status sample_frame(
        const uint16_t* h_last_bf16,
        std::vector<int32_t>& out_codes,
        bool greedy = true,
        float temperature = 0.4f,
        int top_k = 64,
        float repetition_penalty = 1.2f,
        const int32_t* history = nullptr,
        int history_frames = 0);

    // Sums codebook embeddings for one frame: out[h] = sum_q codebook_embed[q*V + codes[q], h].
    Status embed_frame_codes(
        const int32_t* codes,
        std::vector<uint16_t>& out_emb_bf16) const;

    // Decodes [num_frames, 12] codes through LiquidCodec into mono 24 kHz float32 PCM.
    Status decode_codes_to_pcm(
        const int32_t* codes,
        int num_frames,
        std::vector<float>& out_pcm);

    // Convenience: decodes codes directly into 24 kHz 16-bit PCM RIFF/WAVE bytes.
    Status decode_codes_to_wav(
        const int32_t* codes,
        int num_frames,
        std::vector<uint8_t>& out_wav);

private:
    bool ready_ = false;
    Lfm3AudioOutConfig cfg_{};
    const LoomContainer* aloom_ = nullptr;
    const OpsetRegistry* opset_ = nullptr;
    const KernelRegistry* kernels_ = nullptr;
    std::string target_arch_ = "gfx1201";
    int dev_idx_ = -1;
    void* stream_ = nullptr;

    // Cached small host tables for fast frame embedding & codec FSQ/iSTFT.
    std::vector<uint16_t> codebook_emb_bf16_;        // [12 * 2017, 2048]
    std::vector<std::vector<float>> depth_emb_f32_;  // [12][2017 * 1024]
    std::vector<std::vector<float>> depth_norm_f32_; // [12][1024]
    std::vector<float> mask_emb_f32_;                // [1024]
    std::vector<float> depth_lin_b_f32_;             // [12*1024]
    std::vector<float> q_proj_out_w_;                // [256, 48]
    std::vector<float> q_proj_out_b_;                // [256]
    std::vector<float> from_q_w_;                    // [512, 256]
    std::vector<float> from_q_b_;                    // [512]
    std::vector<float> istft_win_;                   // [1280]
};

} // namespace loom
