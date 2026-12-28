#include "loom/lfm3_audio.hpp"
#include "loom/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(LOOM_HAS_HIP)
#include <hip/hip_runtime.h>
#endif

namespace loom {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

double hz_to_mel_slaney(double f) {
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (f >= min_log_hz) return min_log_mel + std::log(f / min_log_hz) / logstep;
    return f / f_sp;
}

double mel_to_hz_slaney(double m) {
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (m >= min_log_mel) return min_log_hz * std::exp(logstep * (m - min_log_mel));
    return f_sp * m;
}

// Returns [num_freq_bins, num_mels] matching transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney").
std::vector<float> build_slaney_mel_filters(int n_fft, int num_mels, double sr) {
    const int n_freqs = n_fft / 2 + 1;
    std::vector<double> fft_freqs(static_cast<size_t>(n_freqs));
    for (int k = 0; k < n_freqs; ++k) {
        fft_freqs[static_cast<size_t>(k)] = (sr * 0.5) * static_cast<double>(k) / static_cast<double>(n_freqs - 1);
    }
    const double mel_min = hz_to_mel_slaney(0.0);
    const double mel_max = hz_to_mel_slaney(sr * 0.5);
    std::vector<double> f_pts(static_cast<size_t>(num_mels + 2));
    for (int i = 0; i < num_mels + 2; ++i) {
        const double m = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(num_mels + 1);
        f_pts[static_cast<size_t>(i)] = mel_to_hz_slaney(m);
    }
    std::vector<float> fb(static_cast<size_t>(n_freqs) * static_cast<size_t>(num_mels), 0.0f);
    for (int m = 0; m < num_mels; ++m) {
        const double f_lo = f_pts[static_cast<size_t>(m)];
        const double f_mid = f_pts[static_cast<size_t>(m + 1)];
        const double f_hi = f_pts[static_cast<size_t>(m + 2)];
        const double d_up = f_mid - f_lo;
        const double d_dn = f_hi - f_mid;
        const double enorm = 2.0 / (f_hi - f_lo);
        for (int k = 0; k < n_freqs; ++k) {
            const double f = fft_freqs[static_cast<size_t>(k)];
            const double up = (f - f_lo) / d_up;
            const double dn = (f_hi - f) / d_dn;
            const double val = std::max(0.0, std::min(up, dn)) * enorm;
            fb[static_cast<size_t>(k) * static_cast<size_t>(num_mels) + static_cast<size_t>(m)] = static_cast<float>(val);
        }
    }
    return fb;
}

Status read_tensor_f32(const LoomContainer& aloom, const std::string& name, std::vector<float>& out) {
    const WeightTensor* wt = aloom.find(name);
    if (!wt || !wt->device_ptr) {
        return Status::error(StatusCode::InvalidArg, "missing audio tensor: " + name);
    }
    size_t n = 0;
    if (Status st = wt->desc.numel(n); !st) return st;
    out.resize(n);
    if (wt->desc.dtype == DType::BF16) {
        std::vector<uint16_t> tmp(n);
#if defined(LOOM_HAS_HIP)
        if (hipMemcpy(tmp.data(), wt->device_ptr, n * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "hipMemcpy failed for " + name);
        }
#else
        std::memcpy(tmp.data(), wt->device_ptr, n * sizeof(uint16_t));
#endif
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(tmp[i]);
        return Status::ok();
    }
    if (wt->desc.dtype == DType::FP32) {
#if defined(LOOM_HAS_HIP)
        if (hipMemcpy(out.data(), wt->device_ptr, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "hipMemcpy failed for " + name);
        }
#else
        std::memcpy(out.data(), wt->device_ptr, n * sizeof(float));
#endif
        return Status::ok();
    }
    return Status::error(StatusCode::Unsupported, "unsupported dtype for audio downsample tensor: " + name);
}

void mask_time_padding(std::vector<float>& buf, int C, int H, int W, int valid_w) {
    if (valid_w >= W) return;
    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < H; ++h) {
            const size_t row = (static_cast<size_t>(c) * H + h) * W;
            for (int w = std::max(0, valid_w); w < W; ++w) buf[row + w] = 0.0f;
        }
    }
}

std::vector<float> conv2d_k3_s2_p1(
    const std::vector<float>& x, int Cin, int H, int W,
    const std::vector<float>& weight, const std::vector<float>& bias,
    int Cout, bool depthwise, int& out_h, int& out_w) {
    out_h = (H + 1) / 2;
    out_w = (W + 1) / 2;
    std::vector<float> y(static_cast<size_t>(Cout) * out_h * out_w, 0.0f);
    for (int co = 0; co < Cout; ++co) {
        const float b = bias[static_cast<size_t>(co)];
        const int ci_start = depthwise ? co : 0;
        const int ci_end = depthwise ? (co + 1) : Cin;
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {
                float acc = b;
                for (int ci = ci_start; ci < ci_end; ++ci) {
                    const int wi_c = depthwise ? 0 : ci;
                    const size_t wbase = (static_cast<size_t>(co) * (depthwise ? 1 : Cin) + wi_c) * 9u;
                    for (int kh = 0; kh < 3; ++kh) {
                        const int ih = oh * 2 + kh - 1;
                        if (ih < 0 || ih >= H) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            const int iw = ow * 2 + kw - 1;
                            if (iw < 0 || iw >= W) continue;
                            acc += x[(static_cast<size_t>(ci) * H + ih) * W + iw] *
                                   weight[wbase + static_cast<size_t>(kh * 3 + kw)];
                        }
                    }
                }
                y[(static_cast<size_t>(co) * out_h + oh) * out_w + ow] = acc;
            }
        }
    }
    return y;
}

std::vector<float> conv2d_k1_silu(
    const std::vector<float>& x, int Cin, int H, int W,
    const std::vector<float>& weight, const std::vector<float>& bias,
    int Cout) {
    const int HW = H * W;
    std::vector<float> y(static_cast<size_t>(Cout) * HW, 0.0f);
    for (int co = 0; co < Cout; ++co) {
        const float b = bias[static_cast<size_t>(co)];
        const size_t wrow = static_cast<size_t>(co) * Cin;
        float* yp = y.data() + static_cast<size_t>(co) * HW;
        for (int hw = 0; hw < HW; ++hw) {
            float acc = b;
            for (int ci = 0; ci < Cin; ++ci) {
                acc += weight[wrow + ci] * x[static_cast<size_t>(ci) * HW + hw];
            }
            yp[hw] = silu_f32(acc);
        }
    }
    return y;
}

} // namespace

Status Lfm3AudioConfig::from_loom(const LoomContainer& aloom, Lfm3AudioConfig& out) {
    out = Lfm3AudioConfig{};
    const auto& m = aloom.meta();
    auto get_i = [&](const char* k, int64_t def) -> int64_t {
        auto it = m.find(k);
        if (it == m.end()) return def;
        if (it->second.type == LoomMetaType::I64) return std::get<int64_t>(it->second.scalar);
        if (it->second.type == LoomMetaType::U64) return static_cast<int64_t>(std::get<uint64_t>(it->second.scalar));
        return def;
    };
    auto get_f = [&](const char* k, double def) -> double {
        auto it = m.find(k);
        if (it == m.end()) return def;
        if (it->second.type == LoomMetaType::F64) return std::get<double>(it->second.scalar);
        if (it->second.type == LoomMetaType::I64) return static_cast<double>(std::get<int64_t>(it->second.scalar));
        if (it->second.type == LoomMetaType::U64) return static_cast<double>(std::get<uint64_t>(it->second.scalar));
        return def;
    };
    out.num_mel_bins = get_i("audio.encoder.num_mel_bins", 128);
    out.conv_channels = get_i("audio.encoder.conv_channels", 256);
    out.hidden_size = get_i("audio.encoder.hidden_size", 768);
    out.sliding_window = get_i("audio.encoder.sliding_window", 32);
    out.intermediate_size = get_i("audio.encoder.lfm.intermediate_size", 2560);
    out.num_hidden_layers = get_i("audio.encoder.lfm.num_hidden_layers", 17);
    out.num_attention_heads = get_i("audio.encoder.lfm.num_attention_heads", 8);
    out.num_key_value_heads = get_i("audio.encoder.lfm.num_key_value_heads", 4);
    out.conv_kernel_size = get_i("audio.encoder.lfm.conv_L_cache", 3);
    out.norm_eps = get_f("audio.encoder.lfm.norm_eps", 1e-5);
    out.rope_theta = get_f("audio.encoder.lfm.rope_parameters.rope_theta", 1000000.0);

    // Default LFM3-Omni 17-layer encoder schedule if metadata omits full array.
    out.layer_is_attn.clear();
    auto it = m.find("audio.encoder.layer_types");
    if (it != m.end() && it->second.type == LoomMetaType::Array &&
        static_cast<int64_t>(it->second.array.size()) == out.num_hidden_layers) {
        for (const auto& elem : it->second.array) {
            const bool is_a = (elem.type == LoomMetaType::String &&
                               std::get<std::string>(elem.scalar) == "full_attention");
            out.layer_is_attn.push_back(is_a ? 1u : 0u);
        }
    } else {
        static const uint8_t kDefault[17] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1};
        out.layer_is_attn.assign(kDefault, kDefault + 17);
    }
    if (const WeightTensor* p2 = aloom.find("model.audio_projector.linear_2.weight"); p2 && p2->desc.rank == 2) {
        out.text_hidden_size = p2->desc.dims[0];
    }
    return Status::ok();
}

Status decode_wav_mono_16k(
    const uint8_t* data, size_t size,
    std::vector<float>& out_pcm) {
    if (!data || size < 44 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        return Status::error(StatusCode::InvalidArg, "invalid WAV header (expected RIFF/WAVE)");
    }
    uint16_t audio_fmt = 0, num_ch = 0, bits = 0;
    uint32_t sample_rate = 0;
    const uint8_t* pcm_data = nullptr;
    uint32_t pcm_bytes = 0;

    size_t off = 12;
    while (off + 8 <= size) {
        const uint8_t* ch_id = data + off;
        const uint32_t ch_sz = read_u32_le(data + off + 4);
        off += 8;
        if (off + ch_sz > size) break;
        if (std::memcmp(ch_id, "fmt ", 4) == 0 && ch_sz >= 16) {
            audio_fmt = read_u16_le(data + off);
            num_ch = read_u16_le(data + off + 2);
            sample_rate = read_u32_le(data + off + 4);
            bits = read_u16_le(data + off + 14);
        } else if (std::memcmp(ch_id, "data", 4) == 0) {
            pcm_data = data + off;
            pcm_bytes = ch_sz;
        }
        off += ch_sz + (ch_sz & 1u);
    }
    if (!pcm_data || num_ch == 0 || sample_rate == 0 || bits == 0) {
        return Status::error(StatusCode::InvalidArg, "WAV missing valid fmt/data chunks");
    }
    const size_t bps = bits / 8u;
    const size_t frame_bytes = bps * num_ch;
    if (frame_bytes == 0) return Status::error(StatusCode::InvalidArg, "WAV invalid frame size");
    const size_t n_frames = pcm_bytes / frame_bytes;
    std::vector<float> mono(n_frames, 0.0f);

    if (audio_fmt == 1 && bits == 16) {
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < num_ch; ++c) {
                const uint8_t* p = pcm_data + i * frame_bytes + c * 2u;
                const int16_t s = static_cast<int16_t>(read_u16_le(p));
                acc += static_cast<float>(s) / 32768.0f;
            }
            mono[i] = acc / static_cast<float>(num_ch);
        }
    } else if (audio_fmt == 3 && bits == 32) {
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < num_ch; ++c) {
                float s = 0.0f;
                std::memcpy(&s, pcm_data + i * frame_bytes + c * 4u, 4);
                acc += s;
            }
            mono[i] = acc / static_cast<float>(num_ch);
        }
    } else if (audio_fmt == 1 && bits == 24) {
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < num_ch; ++c) {
                const uint8_t* p = pcm_data + i * frame_bytes + c * 3u;
                int32_t s = (static_cast<int32_t>(p[0])) |
                            (static_cast<int32_t>(p[1]) << 8) |
                            (static_cast<int32_t>(p[2]) << 16);
                if (s & 0x800000) s |= 0xFF000000;
                acc += static_cast<float>(s) / 8388608.0f;
            }
            mono[i] = acc / static_cast<float>(num_ch);
        }
    } else if (audio_fmt == 1 && bits == 32) {
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < num_ch; ++c) {
                const int32_t s = static_cast<int32_t>(read_u32_le(pcm_data + i * frame_bytes + c * 4u));
                acc += static_cast<float>(static_cast<double>(s) / 2147483648.0);
            }
            mono[i] = acc / static_cast<float>(num_ch);
        }
    } else if (audio_fmt == 1 && bits == 8) {
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < num_ch; ++c) {
                acc += (static_cast<float>(pcm_data[i * frame_bytes + c]) - 128.0f) / 128.0f;
            }
            mono[i] = acc / static_cast<float>(num_ch);
        }
    } else {
        return Status::error(StatusCode::Unsupported, "unsupported WAV format/bit-depth (expected PCM 8/16/24/32 or IEEE float32)");
    }

    if (sample_rate == 16000u || mono.empty()) {
        out_pcm = std::move(mono);
        return Status::ok();
    }
    const double ratio = static_cast<double>(sample_rate) / 16000.0;
    const size_t out_n = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(mono.size()) / ratio)));
    out_pcm.resize(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        const double src = static_cast<double>(i) * ratio;
        const size_t i0 = std::min(static_cast<size_t>(src), mono.size() - 1u);
        const size_t i1 = std::min(i0 + 1u, mono.size() - 1u);
        const float w = static_cast<float>(src - static_cast<double>(i0));
        out_pcm[i] = mono[i0] + (mono[i1] - mono[i0]) * w;
    }
    return Status::ok();
}

Status compute_lfm3_log_mel(
    const float* pcm, size_t num_samples,
    const Lfm3AudioConfig& acfg,
    std::vector<float>& out_mel,
    int& out_num_frames) {
    const int n_fft = static_cast<int>(acfg.n_fft);
    const int hop = static_cast<int>(acfg.hop_length);
    const int win = static_cast<int>(acfg.win_length);
    const int n_mels = static_cast<int>(acfg.num_mel_bins);
    const int n_freqs = n_fft / 2 + 1;

    size_t padded_len = num_samples;
    if (padded_len < static_cast<size_t>(n_fft)) {
        padded_len = static_cast<size_t>(n_fft);
    } else {
        const size_t rem = (padded_len - static_cast<size_t>(n_fft)) % static_cast<size_t>(hop);
        if (rem != 0) padded_len += static_cast<size_t>(hop) - rem;
    }
    std::vector<float> wav(padded_len, 0.0f);
    if (pcm && num_samples > 0) std::memcpy(wav.data(), pcm, num_samples * sizeof(float));

    const int n_frames = 1 + static_cast<int>((padded_len - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop));
    out_num_frames = n_frames;

    // Periodic Hann window matching torch.hann_window(win_length).
    std::vector<double> hann(static_cast<size_t>(n_fft), 0.0);
    for (int n = 0; n < win; ++n) {
        hann[static_cast<size_t>(n)] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(win)));
    }
    // Precompute DFT trig tables [n_freqs, n_fft].
    std::vector<float> cos_t(static_cast<size_t>(n_freqs) * n_fft);
    std::vector<float> sin_t(static_cast<size_t>(n_freqs) * n_fft);
    for (int k = 0; k < n_freqs; ++k) {
        const double w = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n_fft);
        for (int n = 0; n < n_fft; ++n) {
            cos_t[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::cos(w * n));
            sin_t[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::sin(w * n));
        }
    }
    const std::vector<float> fb = build_slaney_mel_filters(n_fft, n_mels, static_cast<double>(acfg.sampling_rate));

    out_mel.assign(static_cast<size_t>(n_mels) * n_frames, 0.0f);
    std::vector<float> frame_w(static_cast<size_t>(n_fft));
    std::vector<float> power(static_cast<size_t>(n_freqs));

    for (int t = 0; t < n_frames; ++t) {
        const float* src = wav.data() + static_cast<size_t>(t) * hop;
        for (int n = 0; n < n_fft; ++n) {
            frame_w[static_cast<size_t>(n)] = src[n] * static_cast<float>(hann[static_cast<size_t>(n)]);
        }
        for (int k = 0; k < n_freqs; ++k) {
            const float* ct = cos_t.data() + static_cast<size_t>(k) * n_fft;
            const float* st = sin_t.data() + static_cast<size_t>(k) * n_fft;
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < n_fft; ++n) {
                const float v = frame_w[static_cast<size_t>(n)];
                re += v * ct[n];
                im += v * st[n];
            }
            power[static_cast<size_t>(k)] = re * re + im * im;
        }
        for (int m = 0; m < n_mels; ++m) {
            float acc = 0.0f;
            for (int k = 0; k < n_freqs; ++k) {
                acc += fb[static_cast<size_t>(k) * n_mels + m] * power[static_cast<size_t>(k)];
            }
            const float lm = std::max(-12.0f, std::log10(std::max(acc, 1e-30f)));
            out_mel[static_cast<size_t>(m) * n_frames + t] = (lm + 4.0f) / 4.0f;
        }
    }
    return Status::ok();
}

Status lfm3_audio_downsample_bf16(
    const float* mel, int num_frames,
    const Lfm3AudioConfig& acfg,
    const LoomContainer& aloom,
    std::vector<uint16_t>& out_feat_bf16,
    int& out_num_tokens) {
    const int n_mels = static_cast<int>(acfg.num_mel_bins);
    const int C = static_cast<int>(acfg.conv_channels);
    const std::string p = "model.audio_encoder.downsample.";
    std::vector<float> ci_w, ci_b, cm_w, cm_b, lm_w, lm_b, ce_w, ce_b, le_w, le_b;
    if (Status st = read_tensor_f32(aloom, p + "conv_in.weight", ci_w); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "conv_in.bias", ci_b); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "conv_mid.weight", cm_w); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "conv_mid.bias", cm_b); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "lin_mid.weight", lm_w); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "lin_mid.bias", lm_b); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "conv_end.weight", ce_w); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "conv_end.bias", ce_b); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "lin_end.weight", le_w); !st) return st;
    if (Status st = read_tensor_f32(aloom, p + "lin_end.bias", le_b); !st) return st;

    std::vector<float> x(mel, mel + static_cast<size_t>(n_mels) * num_frames);
    int h = n_mels, w = num_frames, valid_w = num_frames;
    x = conv2d_k3_s2_p1(x, 1, h, w, ci_w, ci_b, C, false, h, w);
    for (float& v : x) v = silu_f32(v);
    valid_w = (valid_w + 1) / 2;
    mask_time_padding(x, C, h, w, valid_w);

    x = conv2d_k3_s2_p1(x, C, h, w, cm_w, cm_b, C, true, h, w);
    x = conv2d_k1_silu(x, C, h, w, lm_w, lm_b, C);
    valid_w = (valid_w + 1) / 2;
    mask_time_padding(x, C, h, w, valid_w);

    x = conv2d_k3_s2_p1(x, C, h, w, ce_w, ce_b, C, true, h, w);
    x = conv2d_k1_silu(x, C, h, w, le_w, le_b, C);

    // Flatten (C, h) and transpose to [T_tok, C*h] BF16 for GPU lin_out.
    const int F = C * h;
    out_num_tokens = w;
    out_feat_bf16.resize(static_cast<size_t>(w) * F);
    for (int t = 0; t < w; ++t) {
        uint16_t* dst = out_feat_bf16.data() + static_cast<size_t>(t) * F;
        for (int c = 0; c < C; ++c) {
            for (int f = 0; f < h; ++f) {
                dst[static_cast<size_t>(c) * h + f] =
                    f32_to_bf16_rn(x[(static_cast<size_t>(c) * h + f) * w + t]);
            }
        }
    }
    return Status::ok();
}

void build_lfm3_audio_rope_bf16(
    int num_tokens, int head_dim, double rope_theta,
    std::vector<uint16_t>& out_cos, std::vector<uint16_t>& out_sin) {
    const int half = head_dim / 2;
    out_cos.resize(static_cast<size_t>(num_tokens) * half);
    out_sin.resize(static_cast<size_t>(num_tokens) * half);
    std::vector<double> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            1.0 / std::pow(rope_theta, static_cast<double>(2 * i) / static_cast<double>(head_dim));
    }
    for (int t = 0; t < num_tokens; ++t) {
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(t) * inv_freq[static_cast<size_t>(i)];
            out_cos[static_cast<size_t>(t) * half + i] = f32_to_bf16_rn(static_cast<float>(std::cos(ang)));
            out_sin[static_cast<size_t>(t) * half + i] = f32_to_bf16_rn(static_cast<float>(std::sin(ang)));
        }
    }
}

Status build_lfm3_audio_graph(
    const OpsetRegistry& opset,
    const Lfm3AudioConfig& acfg,
    const WeightStore& weights,
    const LoomContainer* aloom,
    int num_tokens,
    void* d_feat, void* d_pos_ids, void* d_cos, void* d_sin,
    Graph& out_graph, std::vector<AudioInputBind>& out_binds) {
    out_graph = Graph{};
    out_binds.clear();
    const int64_t M = num_tokens;
    const int64_t H = acfg.hidden_size;
    const int64_t HQ = acfg.num_attention_heads;
    const int64_t HKV = acfg.num_key_value_heads;
    const int64_t D = H / HQ;
    const int64_t Fin = (acfg.num_mel_bins / 8) * acfg.conv_channels;
    const int64_t Hout = acfg.text_hidden_size;

    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    (void)aloom;

    auto bind_in = [&](const std::string& name, const TensorDesc& td, void* ptr, uint32_t& out_tid) -> Status {
        if (Status st = gb.add_input(name, td, out_tid); !st) return st;
        out_binds.push_back(AudioInputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& out_tid) -> Status {
        const WeightTensor* wt = weights.find(name);
        if (!wt) return Status::error(StatusCode::InvalidArg, "missing audio weight: " + name);
        return bind_in(name, wt->desc, wt->device_ptr, out_tid);
    };
    auto bind_lin_w = [&](const std::string& name, uint32_t& out_tid) -> Status {
        const WeightTensor* wt = weights.find(name);
        if (!wt) return Status::error(StatusCode::InvalidArg, "missing audio linear weight: " + name);
        TensorDesc td = wt->desc;
        if (td.rank == 3 && td.dims[2] == 1) {
            td = TensorDesc::make_dense(td.dtype, {td.dims[0], td.dims[1]});
        }
        return bind_in(name, td, wt->device_ptr, out_tid);
    };
    auto emit_op = [&](const char* op, const std::vector<uint32_t>& ins, const AttrMap& attrs,
                       uint32_t& out_tid) -> Status {
        std::vector<uint32_t> outs;
        if (Status st = gb.add_node("core", op, ins, 1, attrs, {}, outs); !st) return st;
        out_tid = outs[0];
        return Status::ok();
    };
    auto emit_view = [&](uint32_t x, const std::initializer_list<int64_t>& shape, uint32_t& out_tid) -> Status {
        AttrMap va;
        va.set("shape", std::vector<int64_t>(shape));
        std::vector<uint32_t> outs;
        if (Status st = gb.add_node("core", "reshape", {x}, 1, va, {}, outs); !st) return st;
        out_tid = outs[0];
        return Status::ok();
    };

    uint32_t feat = 0, pos = 0, cos_t = 0, sin_t = 0;
    if (Status st = bind_in("feat", TensorDesc::make_dense(DType::BF16, {M, Fin}), d_feat, feat); !st) return st;
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {M}), d_pos_ids, pos); !st) return st;
    if (Status st = bind_in("cos", TensorDesc::make_dense(DType::BF16, {M, D / 2}), d_cos, cos_t); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(DType::BF16, {M, D / 2}), d_sin, sin_t); !st) return st;

    uint32_t lo_w = 0, lo_b = 0, x = 0, x0 = 0;
    if (Status st = bind_lin_w("model.audio_encoder.downsample.lin_out.weight", lo_w); !st) return st;
    if (Status st = bind_w("model.audio_encoder.downsample.lin_out.bias", lo_b); !st) return st;
    if (Status st = emit_op("linear", {feat, lo_w}, AttrMap{}, x0); !st) return st;
    if (Status st = emit_op("bias_add", {x0, lo_b}, AttrMap{}, x); !st) return st;

    AttrMap rms_attrs;
    rms_attrs.set("eps", acfg.norm_eps);
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", D);
    rope_attrs.set("interleaved", false);
    AttrMap sdpa_attrs;
    sdpa_attrs.set("scale", 1.0 / std::sqrt(static_cast<double>(D)));
    sdpa_attrs.set("sliding_window", acfg.sliding_window);

    for (int64_t li = 0; li < acfg.num_hidden_layers; ++li) {
        const std::string p = "model.audio_encoder.lfm.layers." + std::to_string(li) + ".";
        uint32_t on_w = 0, h = 0;
        if (Status st = bind_w(p + "operator_norm.weight", on_w); !st) return st;
        if (Status st = emit_op("rmsnorm", {x, on_w}, rms_attrs, h); !st) return st;

        uint32_t op_out = 0;
        if (!acfg.layer_is_attn[static_cast<size_t>(li)]) {
            uint32_t iw = 0, cw = 0, ow = 0, bcx = 0, co = 0;
            if (Status st = bind_w(p + "conv.in_proj.weight", iw); !st) return st;
            if (Status st = bind_w(p + "conv.conv.weight", cw); !st) return st;
            if (Status st = bind_w(p + "conv.out_proj.weight", ow); !st) return st;
            if (Status st = emit_op("linear", {h, iw}, AttrMap{}, bcx); !st) return st;
            if (Status st = emit_op("lfm3_audio_shortconv", {bcx, cw}, AttrMap{}, co); !st) return st;
            if (Status st = emit_op("linear", {co, ow}, AttrMap{}, op_out); !st) return st;
        } else {
            uint32_t qw = 0, kw = 0, vw = 0, ow = 0, qnw = 0, knw = 0;
            if (Status st = bind_w(p + "self_attn.q_proj.weight", qw); !st) return st;
            if (Status st = bind_w(p + "self_attn.k_proj.weight", kw); !st) return st;
            if (Status st = bind_w(p + "self_attn.v_proj.weight", vw); !st) return st;
            if (Status st = bind_w(p + "self_attn.out_proj.weight", ow); !st) return st;
            if (Status st = bind_w(p + "self_attn.q_layernorm.weight", qnw); !st) return st;
            if (Status st = bind_w(p + "self_attn.k_layernorm.weight", knw); !st) return st;

            uint32_t q = 0, k = 0, v = 0, q3 = 0, k3 = 0, qn = 0, kn = 0;
            uint32_t qh = 0, kh = 0, vh = 0, ao = 0, ao2 = 0;
            if (Status st = emit_op("linear", {h, qw}, AttrMap{}, q); !st) return st;
            if (Status st = emit_op("linear", {h, kw}, AttrMap{}, k); !st) return st;
            if (Status st = emit_op("linear", {h, vw}, AttrMap{}, v); !st) return st;
            if (Status st = emit_view(q, {M * HQ, D}, q3); !st) return st;
            if (Status st = emit_view(k, {M * HKV, D}, k3); !st) return st;
            if (Status st = emit_op("rmsnorm", {q3, qnw}, rms_attrs, qn); !st) return st;
            if (Status st = emit_op("rmsnorm", {k3, knw}, rms_attrs, kn); !st) return st;
            if (Status st = emit_view(qn, {M, HQ, D}, qh); !st) return st;
            if (Status st = emit_view(kn, {M, HKV, D}, kh); !st) return st;
            if (Status st = emit_view(v, {M, HKV, D}, vh); !st) return st;
            std::vector<uint32_t> ro;
            if (Status st = gb.add_node("core", "rope", {qh, kh, cos_t, sin_t, pos}, 2, rope_attrs, {}, ro); !st) return st;
            if (Status st = emit_op("lfm3_audio_sdpa", {ro[0], ro[1], vh}, sdpa_attrs, ao); !st) return st;
            if (Status st = emit_view(ao, {M, HQ * D}, ao2); !st) return st;
            if (Status st = emit_op("linear", {ao2, ow}, AttrMap{}, op_out); !st) return st;
        }
        uint32_t x1 = 0;
        if (Status st = emit_op("add", {x, op_out}, AttrMap{}, x1); !st) return st;

        uint32_t fn_w = 0, w1 = 0, w2 = 0, w3 = 0, fh = 0, g = 0, u = 0, act = 0, fo = 0;
        if (Status st = bind_w(p + "ffn_norm.weight", fn_w); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w1.weight", w1); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w2.weight", w2); !st) return st;
        if (Status st = bind_w(p + "feed_forward.w3.weight", w3); !st) return st;
        if (Status st = emit_op("rmsnorm", {x1, fn_w}, rms_attrs, fh); !st) return st;
        if (Status st = emit_op("linear", {fh, w1}, AttrMap{}, g); !st) return st;
        if (Status st = emit_op("linear", {fh, w3}, AttrMap{}, u); !st) return st;
        if (Status st = emit_op("silu_mul", {g, u}, AttrMap{}, act); !st) return st;
        if (Status st = emit_op("linear", {act, w2}, AttrMap{}, fo); !st) return st;
        if (Status st = emit_op("add", {x1, fo}, AttrMap{}, x); !st) return st;
    }

    // Final embedding_norm + audio_projector (LayerNorm -> linear_1 + bias_gelu -> linear_2 + bias_add).
    uint32_t en_w = 0, xn = 0;
    if (Status st = bind_w("model.audio_encoder.lfm.embedding_norm.weight", en_w); !st) return st;
    if (Status st = emit_op("rmsnorm", {x, en_w}, rms_attrs, xn); !st) return st;

    uint32_t ln_w = 0, ln_b = 0, l1_w = 0, l1_b = 0, l2_w = 0, l2_b = 0;
    if (Status st = bind_w("model.audio_projector.layer_norm.weight", ln_w); !st) return st;
    if (Status st = bind_w("model.audio_projector.layer_norm.bias", ln_b); !st) return st;
    if (Status st = bind_w("model.audio_projector.linear_1.weight", l1_w); !st) return st;
    if (Status st = bind_w("model.audio_projector.linear_1.bias", l1_b); !st) return st;
    if (Status st = bind_w("model.audio_projector.linear_2.weight", l2_w); !st) return st;
    if (Status st = bind_w("model.audio_projector.linear_2.bias", l2_b); !st) return st;

    AttrMap ln_attrs;
    ln_attrs.set("eps", acfg.projector_layer_norm_eps);
    uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, p_out = 0;
    if (Status st = emit_op("layernorm", {xn, ln_w, ln_b}, ln_attrs, p0); !st) return st;
    if (Status st = emit_op("linear", {p0, l1_w}, AttrMap{}, p1); !st) return st;
    if (Status st = emit_op("bias_gelu", {p1, l1_b}, AttrMap{}, p2); !st) return st;
    if (Status st = emit_op("linear", {p2, l2_w}, AttrMap{}, p3); !st) return st;
    if (Status st = emit_op("bias_add", {p3, l2_b}, AttrMap{}, p_out); !st) return st;
    if (Status st = gb.mark_output(p_out, "audio_embeds"); !st) return st;
    (void)Hout;
    return gb.finalize(out_graph);
}

Lfm3AudioRunner::~Lfm3AudioRunner() {
#if defined(LOOM_HAS_HIP)
    if (stream_) {
        (void)hipStreamDestroy(static_cast<hipStream_t>(stream_));
        stream_ = nullptr;
    }
#endif
}

Status Lfm3AudioRunner::load(
    const std::string& aloom_path, const LoomContainer& text_loom,
    const OpsetRegistry& opset, const KernelRegistry& kernels,
    const std::string& target_arch, int device_index) {
#if !defined(LOOM_HAS_HIP)
    (void)aloom_path; (void)text_loom; (void)opset; (void)kernels; (void)target_arch; (void)device_index;
    return Status::error(StatusCode::Unsupported, "Lfm3AudioRunner requires HIP");
#else
    auto al = std::make_unique<LoomContainer>();
    if (Status st = LoomContainer::open_and_load_file(aloom_path, *al); !st) return st;
    if (Status st = al->validate_companion(text_loom); !st) return st;
    if (Status st = Lfm3AudioConfig::from_loom(*al, acfg_); !st) return st;
    aloom_ = std::move(al);
    opset_ = &opset;
    kernels_ = &kernels;
    target_arch_ = target_arch;
    dev_idx_ = device_index;
    summary_ = aloom_path + " (role=" + aloom_->role() + ", tensors=" +
               std::to_string(aloom_->tensor_count()) + ")";
    loaded_ = true;
    return Status::ok();
#endif
}

Status Lfm3AudioRunner::encode_wav_bytes(
    const uint8_t* data, size_t size,
    std::vector<uint16_t>& out_embeds_bf16,
    int& out_num_tokens) {
#if !defined(LOOM_HAS_HIP)
    (void)data; (void)size; (void)out_embeds_bf16; (void)out_num_tokens;
    return Status::error(StatusCode::Unsupported, "Lfm3AudioRunner requires HIP");
#else
    if (!loaded_ || !aloom_ || !opset_ || !kernels_) {
        return Status::error(StatusCode::InvalidArg, "audio runner not loaded");
    }
    std::vector<float> pcm;
    if (Status st = decode_wav_mono_16k(data, size, pcm); !st) return st;
    std::vector<float> mel;
    int n_frames = 0;
    if (Status st = compute_lfm3_log_mel(pcm.data(), pcm.size(), acfg_, mel, n_frames); !st) return st;
    std::vector<uint16_t> feat_bf16;
    int n_tok = 0;
    if (Status st = lfm3_audio_downsample_bf16(mel.data(), n_frames, acfg_, *aloom_, feat_bf16, n_tok); !st) return st;

    if (dev_idx_ >= 0 && hipSetDevice(dev_idx_) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "audio hipSetDevice failed");
    }
    if (!stream_) {
        hipStream_t st = nullptr;
        if (hipStreamCreate(&st) != hipSuccess) return Status::error(StatusCode::BackendError, "audio hipStreamCreate failed");
        stream_ = st;
    }
    const int D = static_cast<int>(acfg_.hidden_size / acfg_.num_attention_heads);
    const size_t feat_bytes = feat_bf16.size() * sizeof(uint16_t);
    const size_t pos_bytes = static_cast<size_t>(n_tok) * sizeof(int32_t);
    const size_t cs_bytes = static_cast<size_t>(n_tok) * (D / 2) * sizeof(uint16_t);
    std::vector<int32_t> pos(static_cast<size_t>(n_tok));
    for (int i = 0; i < n_tok; ++i) pos[static_cast<size_t>(i)] = i;
    std::vector<uint16_t> hcos, hsin;
    build_lfm3_audio_rope_bf16(n_tok, D, acfg_.rope_theta, hcos, hsin);

    void *d_feat = nullptr, *d_pos = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_out = nullptr;
    auto cleanup = [&]() {
        if (d_feat) (void)hipFree(d_feat);
        if (d_pos) (void)hipFree(d_pos);
        if (d_cos) (void)hipFree(d_cos);
        if (d_sin) (void)hipFree(d_sin);
        if (d_out) (void)hipFree(d_out);
    };
    const size_t out_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(acfg_.text_hidden_size);
    if (hipMalloc(&d_feat, feat_bytes) != hipSuccess ||
        hipMalloc(&d_pos, pos_bytes) != hipSuccess ||
        hipMalloc(&d_cos, cs_bytes) != hipSuccess ||
        hipMalloc(&d_sin, cs_bytes) != hipSuccess ||
        hipMalloc(&d_out, out_elems * sizeof(uint16_t)) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::OutOfMemory, "failed allocating LFM3 audio buffers");
    }
    if (hipMemcpy(d_feat, feat_bf16.data(), feat_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_pos, pos.data(), pos_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_cos, hcos.data(), cs_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_sin, hsin.data(), cs_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "failed uploading LFM3 audio inputs");
    }

    Graph ag;
    std::vector<AudioInputBind> abinds;
    if (Status st = build_lfm3_audio_graph(*opset_, acfg_, *aloom_, aloom_.get(), n_tok,
                                           d_feat, d_pos, d_cos, d_sin, ag, abinds); !st) {
        cleanup();
        return st;
    }
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = target_arch_;
    opts.enable_hip_graph = false;
    Executable exec;
    if (Status st = Executable::compile(ag, *opset_, *kernels_, opts, exec); !st) {
        cleanup();
        return st;
    }
    Bindings b(exec);
    for (const auto& ab : abinds) {
        if (Status st = b.set_input(ab.input_index, ab.device_ptr); !st) {
            cleanup();
            return st;
        }
    }
    if (Status st = b.set_output(0u, d_out); !st) {
        cleanup();
        return st;
    }
    if (Status st = exec.run(b, static_cast<hipStream_t>(stream_)); !st) {
        cleanup();
        return st;
    }
    if (hipStreamSynchronize(static_cast<hipStream_t>(stream_)) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "audio stream sync failed");
    }
    out_embeds_bf16.resize(out_elems);
    if (hipMemcpy(out_embeds_bf16.data(), d_out, out_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
        cleanup();
        return Status::error(StatusCode::BackendError, "audio output D2H failed");
    }
    out_num_tokens = n_tok;
    cleanup();
    return Status::ok();
#endif
}

} // namespace loom
