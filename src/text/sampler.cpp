#include "loom/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace loom {
namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();
constexpr double kPosInf = std::numeric_limits<double>::infinity();

float bf16_bits_to_float(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace

Sampler::Sampler() : Sampler(SamplerConfig{}) {}

Sampler::Sampler(const SamplerConfig& config)
    : config_(config), rng_(config.seed) {}

void Sampler::set_config(const SamplerConfig& config) {
    const bool seed_changed = config.seed != config_.seed;
    config_ = config;
    if (seed_changed) rng_.seed(config_.seed);
}

void Sampler::seed(uint64_t seed) {
    config_.seed = seed;
    rng_.seed(seed);
}

double Sampler::next_uniform() {
    // 53 bits of entropy -> [0, 1)
    return static_cast<double>(rng_() >> 11) * (1.0 / 9007199254740992.0);
}

Status Sampler::validate_config() const {
    if (std::isnan(config_.temperature) || std::isinf(config_.temperature)) {
        return Status::error(StatusCode::InvalidArg, "sampler temperature must be finite");
    }
    if (!std::isfinite(config_.top_p) || config_.top_p < 0.0) {
        return Status::error(StatusCode::InvalidArg, "sampler top_p must be finite and >= 0");
    }
    if (!std::isfinite(config_.min_p) || config_.min_p < 0.0 || config_.min_p > 1.0) {
        return Status::error(StatusCode::InvalidArg, "sampler min_p must be in [0, 1]");
    }
    if (!std::isfinite(config_.repetition_penalty) || config_.repetition_penalty <= 0.0) {
        return Status::error(StatusCode::InvalidArg, "sampler repetition_penalty must be > 0");
    }
    return Status::ok();
}

Status Sampler::sample(const float* logits, size_t n,
                       const int32_t* history, size_t history_len,
                       SampleResult& out) {
    out = SampleResult{};
    if (!logits || n == 0) {
        return Status::error(StatusCode::InvalidArg, "sampler requires non-empty logits");
    }
    if (Status st = validate_config(); !st) return st;

    std::vector<double> scores(n);
    for (size_t i = 0; i < n; ++i) {
        double v = static_cast<double>(logits[i]);
        if (std::isnan(v)) v = kNegInf;
        scores[i] = v;
    }

    // 1. Repetition penalty (once per unique token id in history).
    if (config_.repetition_penalty != 1.0 && history && history_len > 0) {
        std::unordered_set<int32_t> seen;
        seen.reserve(std::min<size_t>(history_len, 1024u));
        const double pen = config_.repetition_penalty;
        for (size_t i = 0; i < history_len; ++i) {
            const int32_t id = history[i];
            if (id < 0 || static_cast<size_t>(id) >= n) continue;
            if (!seen.insert(id).second) continue;
            double& s = scores[static_cast<size_t>(id)];
            if (std::isnan(s)) continue;
            if (s > 0.0) s /= pen;
            else s *= pen;
        }
    }

    // 2. Greedy path.
    if (config_.temperature <= 0.0) {
        int32_t best = -1;
        double best_v = kNegInf;
        for (size_t i = 0; i < n; ++i) {
            if (scores[i] > best_v) {
                best_v = scores[i];
                best = static_cast<int32_t>(i);
            }
        }
        if (best < 0) {
            return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
        }
        out.token = best;
        out.logprob = 0.0;
        return Status::ok();
    }

    const double inv_t = 1.0 / config_.temperature;
    for (double& s : scores) {
        if (s != kNegInf) s *= inv_t;
    }

    const bool need_truncate = config_.top_k > 0 || config_.top_p < 1.0 || config_.min_p > 0.0;

    if (!need_truncate) {
        // Fast path: full softmax without sorting.
        double max_v = kNegInf;
        for (double s : scores) max_v = std::max(max_v, s);
        if (max_v == kNegInf) {
            return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
        }
        double sum = 0.0;
        if (max_v == kPosInf) {
            for (double s : scores) sum += (s == kPosInf) ? 1.0 : 0.0;
            if (sum == 0.0) {
                return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
            }
            double pick = next_uniform() * sum;
            double acc = 0.0;
            size_t chosen = 0;
            for (size_t i = 0; i < n; ++i) {
                if (scores[i] != kPosInf) continue;
                acc += 1.0;
                chosen = i;
                if (pick < acc) break;
            }
            out.token = static_cast<int32_t>(chosen);
            out.logprob = -std::log(sum);
            return Status::ok();
        }
        std::vector<double> weights(n);
        for (size_t i = 0; i < n; ++i) {
            if (scores[i] == kNegInf) {
                weights[i] = 0.0;
            } else {
                weights[i] = std::exp(scores[i] - max_v);
                sum += weights[i];
            }
        }
        if (!(sum > 0.0)) {
            return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
        }
        const double pick = next_uniform() * sum;
        double acc = 0.0;
        size_t chosen = n - 1;
        for (size_t i = 0; i < n; ++i) {
            if (weights[i] <= 0.0) continue;
            acc += weights[i];
            chosen = i;
            if (pick < acc) break;
        }
        out.token = static_cast<int32_t>(chosen);
        out.logprob = std::log(weights[chosen] / sum);
        return Status::ok();
    }

    // Truncated sampling: collect finite candidates sorted by score desc, id asc.
    std::vector<std::pair<double, int32_t>> cand;
    cand.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (scores[i] == kNegInf) continue;
        cand.emplace_back(scores[i], static_cast<int32_t>(i));
    }
    if (cand.empty()) {
        return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    // 3. top_k
    if (config_.top_k > 0 && static_cast<size_t>(config_.top_k) < cand.size()) {
        cand.resize(static_cast<size_t>(config_.top_k));
    }

    // softmax over remaining candidates
    const double max_v = cand[0].first;
    std::vector<double> probs(cand.size());
    double sum = 0.0;
    if (max_v == kPosInf) {
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = (cand[i].first == kPosInf) ? 1.0 : 0.0;
            sum += probs[i];
        }
    } else {
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp(cand[i].first - max_v);
            sum += probs[i];
        }
    }
    if (!(sum > 0.0)) {
        return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
    }
    for (double& p : probs) p /= sum;

    size_t keep = cand.size();

    // 4. top_p: keep tokens while the cumulative probability before the token
    // is <= top_p (HuggingFace shifted-cumsum semantics); always keep >= 1.
    if (config_.top_p < 1.0) {
        if (config_.top_p <= 0.0) {
            keep = 1;
        } else {
            double cum = 0.0;
            keep = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                if (keep > 0 && cum > config_.top_p) break;
                cum += probs[i];
                ++keep;
            }
            if (keep == 0) keep = 1;
        }
    }

    // 5. min_p: prob >= min_p * max_prob (max_prob is cand[0] before truncation).
    if (config_.min_p > 0.0 && keep > 0) {
        const double threshold = config_.min_p * probs[0];
        size_t kept_by_minp = 0;
        for (size_t i = 0; i < keep; ++i) {
            if (i == 0 || probs[i] >= threshold) ++kept_by_minp;
            else break; // probs are sorted descending
        }
        if (kept_by_minp > 0) keep = kept_by_minp;
    }

    if (keep == 0) keep = 1;
    if (keep == 1) {
        out.token = cand[0].second;
        out.logprob = 0.0;
        return Status::ok();
    }

    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
    if (!(kept_sum > 0.0)) {
        out.token = cand[0].second;
        out.logprob = 0.0;
        return Status::ok();
    }

    const double pick = next_uniform() * kept_sum;
    double acc = 0.0;
    size_t chosen = keep - 1;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        chosen = i;
        if (pick < acc) break;
    }
    out.token = cand[chosen].second;
    out.logprob = std::log(probs[chosen] / kept_sum);
    return Status::ok();
}

Status Sampler::sample_bf16(const uint16_t* logits, size_t n,
                            const int32_t* history, size_t history_len,
                            SampleResult& out) {
    out = SampleResult{};
    if (!logits || n == 0) {
        return Status::error(StatusCode::InvalidArg, "sampler requires non-empty logits");
    }
    std::vector<float> f32(n);
    for (size_t i = 0; i < n; ++i) f32[i] = bf16_bits_to_float(logits[i]);
    return sample(f32.data(), n, history, history_len, out);
}

} // namespace loom
