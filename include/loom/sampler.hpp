#pragma once

#include "loom/types.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace loom {

// Host-side token sampler for one logits row.
//
// Order of transforms (matches common HuggingFace / llama.cpp pipelines):
//   1. repetition_penalty on tokens present in `history` (applied once per
//      unique token id)
//   2. temperature (temperature <= 0 selects the greedy argmax)
//   3. top_k (keep k highest logits)
//   4. top_p (nucleus sampling: keeps tokens while the cumulative probability
//      before the token is <= top_p; always keeps at least one token)
//   5. min_p (keep tokens with prob >= min_p * max_prob)
//   6. weighted draw using a seeded std::mt19937_64
struct SamplerConfig {
    double temperature = 1.0;          // <= 0 => greedy
    int32_t top_k = 0;                 // <= 0 => disabled
    double top_p = 1.0;                // >= 1 => disabled, 0 => top-1 only
    double min_p = 0.0;                // 0 => disabled, must be in [0, 1]
    double repetition_penalty = 1.0;   // 1 => disabled, must be > 0
    uint64_t seed = 0x4C4F4F4DULL;
};

struct SampleResult {
    int32_t token = 0;
    double logprob = 0.0; // log prob after transforms/filtering (0 for greedy)
};

class Sampler {
public:
    Sampler();
    explicit Sampler(const SamplerConfig& config);

    void set_config(const SamplerConfig& config);
    const SamplerConfig& config() const { return config_; }

    // Resets the PRNG state to a specific seed (also updates config().seed).
    void seed(uint64_t seed);

    Status validate_config() const;

    // logits: FP32 row of length n; history: token ids penalized by
    // repetition_penalty (may be null / empty).
    Status sample(const float* logits, size_t n,
                  const int32_t* history, size_t history_len,
                  SampleResult& out);
    Status sample(const float* logits, size_t n,
                  const std::vector<int32_t>& history,
                  SampleResult& out) {
        return sample(logits, n, history.data(), history.size(), out);
    }

    // Convenience overload for BF16 bit patterns (as stored by loom logits).
    Status sample_bf16(const uint16_t* logits, size_t n,
                       const int32_t* history, size_t history_len,
                       SampleResult& out);
    Status sample_bf16(const uint16_t* logits, size_t n,
                       const std::vector<int32_t>& history,
                       SampleResult& out) {
        return sample_bf16(logits, n, history.data(), history.size(), out);
    }

    // Exact speculative-sampling verification for a proposed draft token against
    // this sampler's target distribution p(x) (one-hot proposal q = delta(draft_token)):
    //   - accepts `draft_token` with probability p(draft_token)
    //   - otherwise resamples from p(x) \ {draft_token} normalized
    // `out.token` is always the committed token (draft_token when accepted, or the
    // replacement draw when rejected) with its target log-probability `out.logprob`.
    Status verify_draft_bf16(const uint16_t* logits, size_t n,
                             const int32_t* history, size_t history_len,
                             int32_t draft_token,
                             bool& accepted_out,
                             SampleResult& out);

private:
    double next_uniform();

    SamplerConfig config_{};
    std::mt19937_64 rng_;
};

} // namespace loom
