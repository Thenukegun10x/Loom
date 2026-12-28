#pragma once

#include "loom/graph.hpp"
#include "loom/loom_container.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/types.hpp"
#include "loom/weight_store.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace loom {

struct Lfm3AudioConfig {
    int64_t num_mel_bins = 128;
    int64_t sampling_rate = 16000;
    int64_t n_fft = 400;
    int64_t hop_length = 160;
    int64_t win_length = 400;
    int64_t conv_channels = 256;
    int64_t hidden_size = 768;
    int64_t intermediate_size = 2560;
    int64_t num_hidden_layers = 17;
    int64_t num_attention_heads = 8;
    int64_t num_key_value_heads = 4;
    int64_t conv_kernel_size = 3;
    int64_t sliding_window = 32;
    int64_t text_hidden_size = 2048;
    double norm_eps = 1e-5;
    double projector_layer_norm_eps = 1e-5;
    double rope_theta = 1000000.0;
    // Per-layer kind: 0 = conv, 1 = full_attention.
    std::vector<uint8_t> layer_is_attn;

    static Status from_loom(const LoomContainer& aloom, Lfm3AudioConfig& out);
};

// Decodes RIFF/WAVE bytes (PCM 8/16/24/32 or IEEE float32, mono or multi-channel)
// into mono float32 samples at 16 kHz (linearly resampled if needed).
Status decode_wav_mono_16k(
    const uint8_t* data, size_t size,
    std::vector<float>& out_pcm);

// Exact Lfm3OmniFeatureExtractor log-mel spectrogram:
// Slaney 128-bin mel filterbank, Hann window 400, n_fft 400, hop 160, center=False.
// Output shape: [num_mel_bins, out_num_frames] row-major float32.
Status compute_lfm3_log_mel(
    const float* pcm, size_t num_samples,
    const Lfm3AudioConfig& acfg,
    std::vector<float>& out_mel,
    int& out_num_frames);

// Runs Lfm3OmniDownsampler (3 stride-2 conv blocks with padding masks) on CPU,
// returning flattened [out_num_tokens, (num_mel_bins/8) * conv_channels] BF16
// ready for GPU `downsample.lin_out`.
Status lfm3_audio_downsample_bf16(
    const float* mel, int num_frames,
    const Lfm3AudioConfig& acfg,
    const LoomContainer& aloom,
    std::vector<uint16_t>& out_feat_bf16,
    int& out_num_tokens);

void build_lfm3_audio_rope_bf16(
    int num_tokens, int head_dim, double rope_theta,
    std::vector<uint16_t>& out_cos, std::vector<uint16_t>& out_sin);

struct AudioInputBind {
    uint32_t input_index = 0;
    void* device_ptr = nullptr;
};

// Builds GPU graph: downsample.lin_out -> 17-layer LFM2 encoder -> embedding_norm -> audio_projector.
// Output: BF16 [num_tokens, text_hidden_size]
Status build_lfm3_audio_graph(
    const OpsetRegistry& opset,
    const Lfm3AudioConfig& acfg,
    const WeightStore& weights,
    const LoomContainer* aloom,
    int num_tokens,
    void* d_feat, void* d_pos_ids, void* d_cos, void* d_sin,
    Graph& out_graph, std::vector<AudioInputBind>& out_binds);

class Lfm3AudioRunner {
public:
    Lfm3AudioRunner() = default;
    ~Lfm3AudioRunner();
    Lfm3AudioRunner(const Lfm3AudioRunner&) = delete;
    Lfm3AudioRunner& operator=(const Lfm3AudioRunner&) = delete;

    Status load(const std::string& aloom_path, const LoomContainer& text_loom,
                const OpsetRegistry& opset, const KernelRegistry& kernels,
                const std::string& target_arch, int device_index);

    bool is_loaded() const { return loaded_; }
    const Lfm3AudioConfig& config() const { return acfg_; }
    const std::string& summary() const { return summary_; }
    size_t tensor_count() const { return aloom_ ? aloom_->tensor_count() : 0u; }
    const LoomContainer* container() const { return aloom_.get(); }

    Status encode_wav_bytes(
        const uint8_t* data, size_t size,
        std::vector<uint16_t>& out_embeds_bf16,
        int& out_num_tokens);

private:
    bool loaded_ = false;
    Lfm3AudioConfig acfg_{};
    std::unique_ptr<LoomContainer> aloom_;
    const OpsetRegistry* opset_ = nullptr;
    const KernelRegistry* kernels_ = nullptr;
    std::string target_arch_ = "gfx1201";
    int dev_idx_ = -1;
    std::string summary_;
    void* stream_ = nullptr;
};

} // namespace loom
