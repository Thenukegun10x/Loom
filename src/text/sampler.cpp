#include "loom/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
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

template <typename ReadScoreFn>
Status sample_impl(size_t n,
                   const SamplerConfig& cfg,
                   const int32_t* history,
                   size_t history_len,
                   ReadScoreFn&& read_raw,
                   double u_draw,
                   bool has_draft,
                   int32_t draft_token,
                   bool& accepted_out,
                   SampleResult& out) {
    out = SampleResult{};
    accepted_out = false;
    if (n == 0) {
        return Status::error(StatusCode::InvalidArg, "sampler requires non-empty logits");
    }

    // Optional repetition penalty overrides only unique tokens present in history.
    thread_local std::unordered_map<int32_t, double> pen_overrides;
    const bool use_pen = (cfg.repetition_penalty != 1.0 && history && history_len > 0);
    if (use_pen) {
        pen_overrides.clear();
        pen_overrides.reserve(std::min<size_t>(history_len, 4096u));
        const double pen = cfg.repetition_penalty;
        for (size_t i = 0; i < history_len; ++i) {
            const int32_t id = history[i];
            if (id < 0 || static_cast<size_t>(id) >= n) continue;
            if (pen_overrides.find(id) != pen_overrides.end()) continue;
            double v = read_raw(static_cast<size_t>(id));
            if (std::isnan(v)) continue;
            v = (v > 0.0) ? (v / pen) : (v * pen);
            pen_overrides.emplace(id, v);
        }
    }

    auto read_logit = [&](size_t i) -> double {
        if (use_pen) {
            auto it = pen_overrides.find(static_cast<int32_t>(i));
            if (it != pen_overrides.end()) return it->second;
        }
        const double v = read_raw(i);
        return std::isnan(v) ? kNegInf : v;
    };

    // 1. Greedy path (single pass, zero allocations).
    if (cfg.temperature <= 0.0) {
        int32_t best = -1;
        double best_v = kNegInf;
        for (size_t i = 0; i < n; ++i) {
            const double v = read_logit(i);
            if (v > best_v) {
                best_v = v;
                best = static_cast<int32_t>(i);
            }
        }
        if (best < 0) {
            return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
        }
        accepted_out = has_draft && (best == draft_token);
        out.token = best;
        out.logprob = 0.0;
        return Status::ok();
    }

    const double inv_t = 1.0 / cfg.temperature;
    auto read_scaled = [&](size_t i) -> double {
        const double v = read_logit(i);
        return (v == kNegInf) ? kNegInf : (v * inv_t);
    };

    // Find global max in one allocation-free scan.
    double max_v = kNegInf;
    for (size_t i = 0; i < n; ++i) {
        const double s = read_scaled(i);
        if (s > max_v) max_v = s;
    }
    if (max_v == kNegInf) {
        return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
    }

    auto finish_from_sparse = [&](const std::vector<std::pair<double, int32_t>>& cands,
                                  const std::vector<double>& probs,
                                  size_t keep) -> Status {
        if (keep <= 1) {
            accepted_out = has_draft && (cands[0].second == draft_token);
            out.token = cands[0].second;
            out.logprob = 0.0;
            return Status::ok();
        }
        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
        if (!(kept_sum > 0.0)) {
            accepted_out = has_draft && (cands[0].second == draft_token);
            out.token = cands[0].second;
            out.logprob = 0.0;
            return Status::ok();
        }
        if (has_draft) {
            size_t d_idx = keep;
            double p_d = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                if (cands[i].second == draft_token) {
                    d_idx = i;
                    p_d = probs[i] / kept_sum;
                    break;
                }
            }
            if (d_idx < keep && u_draw < p_d) {
                accepted_out = true;
                out.token = draft_token;
                out.logprob = std::log(p_d);
                return Status::ok();
            }
            accepted_out = false;
            const double rem_mass = kept_sum - (d_idx < keep ? probs[d_idx] : 0.0);
            if (!(rem_mass > 0.0)) {
                accepted_out = (d_idx < keep);
                out.token = cands[0].second;
                out.logprob = std::log(probs[0] / kept_sum);
                return Status::ok();
            }
            const double u_rem = (p_d < 1.0) ? ((u_draw - p_d) / (1.0 - p_d)) : 0.0;
            const double pick = std::clamp(u_rem, 0.0, 1.0) * rem_mass;
            double acc = 0.0;
            size_t chosen = 0;
            for (size_t i = 0; i < keep; ++i) {
                if (i == d_idx) continue;
                acc += probs[i];
                chosen = i;
                if (pick < acc) break;
            }
            out.token = cands[chosen].second;
            out.logprob = std::log(probs[chosen] / kept_sum);
            return Status::ok();
        }
        const double pick = u_draw * kept_sum;
        double acc = 0.0;
        size_t chosen = keep - 1;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[i];
            chosen = i;
            if (pick < acc) break;
        }
        out.token = cands[chosen].second;
        out.logprob = std::log(probs[chosen] / kept_sum);
        return Status::ok();
    };

    // Handle +inf ties identically across truncated and non-truncated paths.
    if (max_v == kPosInf) {
        thread_local std::vector<std::pair<double, int32_t>> inf_cands;
        thread_local std::vector<double> inf_probs;
        inf_cands.clear();
        for (size_t i = 0; i < n; ++i) {
            if (read_scaled(i) == kPosInf) inf_cands.emplace_back(kPosInf, static_cast<int32_t>(i));
        }
        if (inf_cands.empty()) {
            return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
        }
        size_t limit = inf_cands.size();
        if (cfg.top_k > 0) limit = std::min(limit, static_cast<size_t>(cfg.top_k));
        if (cfg.top_p <= 0.0) limit = 1;
        inf_probs.assign(limit, 1.0 / static_cast<double>(limit));
        return finish_from_sparse(inf_cands, inf_probs, limit);
    }

    const bool need_truncate = cfg.top_k > 0 || cfg.top_p < 1.0 || cfg.min_p > 0.0;
    if (!need_truncate) {
        // Fast full-softmax path with reused scratch buffer.
        thread_local std::vector<double> weights;
        weights.resize(n);
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double s = read_scaled(i);
            if (s == kNegInf) {
                weights[i] = 0.0;
            } else {
                const double w = std::exp(s - max_v);
                weights[i] = w;
                sum += w;
            }
        }
        if (!(sum > 0.0)) {
            return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
        }
        if (has_draft) {
            const double w_d = (draft_token >= 0 && static_cast<size_t>(draft_token) < n)
                                   ? weights[static_cast<size_t>(draft_token)]
                                   : 0.0;
            const double p_d = w_d / sum;
            if (w_d > 0.0 && u_draw < p_d) {
                accepted_out = true;
                out.token = draft_token;
                out.logprob = std::log(p_d);
                return Status::ok();
            }
            const double rem_mass = sum - w_d;
            if (!(rem_mass > 0.0)) {
                accepted_out = true;
                out.token = draft_token;
                out.logprob = 0.0;
                return Status::ok();
            }
            const double u_rem = (p_d < 1.0) ? ((u_draw - p_d) / (1.0 - p_d)) : 0.0;
            const double pick = std::clamp(u_rem, 0.0, 1.0) * rem_mass;
            double acc = 0.0;
            size_t chosen = 0;
            for (size_t i = 0; i < n; ++i) {
                if (weights[i] <= 0.0 || static_cast<int32_t>(i) == draft_token) continue;
                acc += weights[i];
                chosen = i;
                if (pick < acc) break;
            }
            out.token = static_cast<int32_t>(chosen);
            out.logprob = std::log(weights[chosen] / sum);
            return Status::ok();
        }
        const double pick = u_draw * sum;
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

    // Fast exact truncation:
    //  - When top_p < 1.0 and top_k <= 0, build a 256-bin log-distance histogram
    //    over [max_v - 16, max_v] during one linear exp pass to compute BOTH the
    //    exact full-vocab denominator `full_sum` and a tight cutoff logit `cut_s`
    //    guaranteed to cover the entire top_p nucleus — avoiding O(V log V) sort!
    //  - When top_k > 0 or min_p > 0, collect only survivors above a provable bound.
    thread_local std::vector<std::pair<double, int32_t>> cand;
    thread_local std::vector<double> probs;

    auto cmp_desc = [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    double known_full_sum = 0.0;
    bool collected = false;

    if (cfg.top_p < 1.0 && cfg.top_p > 0.0 && cfg.top_k <= 0) {
        constexpr int kBins = 256;
        constexpr double kRange = 16.0;
        constexpr double kInvBinW = static_cast<double>(kBins) / kRange; // 16 bins per unit logit
        double bin_mass[kBins] = {};
        double total_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double s = read_scaled(i);
            if (s == kNegInf) continue;
            const double d = max_v - s;
            const double w = std::exp(-d);
            total_sum += w;
            if (d < kRange) {
                int b = static_cast<int>(d * kInvBinW);
                if (b < 0) b = 0;
                else if (b >= kBins) b = kBins - 1;
                bin_mass[b] += w;
            }
        }
        if (!(total_sum > 0.0)) {
            return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
        }
        double cum = 0.0;
        int stop_b = -1;
        const double need = cfg.top_p * total_sum;
        for (int b = 0; b < kBins; ++b) {
            cum += bin_mass[b];
            if (cum > need) {
                stop_b = b;
                break;
            }
        }
        if (stop_b >= 0) {
            const double cut_s = max_v - (static_cast<double>(stop_b + 1) / kInvBinW) - 1e-6;
            cand.clear();
            for (size_t i = 0; i < n; ++i) {
                const double s = read_scaled(i);
                if (s >= cut_s) cand.emplace_back(s, static_cast<int32_t>(i));
            }
            if (!cand.empty()) {
                known_full_sum = total_sum;
                collected = true;
            }
        }
    }

    if (!collected) {
        auto collect_and_check = [&](double margin, bool use_margin) -> bool {
            cand.clear();
            const double thresh = max_v - margin;
            size_t skipped = 0;
            for (size_t i = 0; i < n; ++i) {
                const double s = read_scaled(i);
                if (s == kNegInf) continue;
                if (!use_margin || s >= thresh) {
                    cand.emplace_back(s, static_cast<int32_t>(i));
                } else {
                    ++skipped;
                }
            }
            if (cand.empty()) return false;
            if (!use_margin || skipped == 0) return true;
            if (cfg.top_k > 0 && cand.size() >= static_cast<size_t>(cfg.top_k)) return true;
            if (cfg.top_p >= 1.0 && cfg.top_k <= 0 && cfg.min_p > 0.0 && -margin < std::log(cfg.min_p)) {
                return true;
            }
            if (cfg.top_p <= 0.0) return true;
            return false;
        };

        if (!collect_and_check(16.0, /*use_margin=*/true)) {
            if (!collect_and_check(0.0, /*use_margin=*/false)) {
                return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
            }
        }
    }

    if (cfg.top_k > 0 && static_cast<size_t>(cfg.top_k) < cand.size()) {
        const size_t k = static_cast<size_t>(cfg.top_k);
        std::partial_sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(k), cand.end(), cmp_desc);
        cand.resize(k);
    } else {
        std::sort(cand.begin(), cand.end(), cmp_desc);
    }

    probs.resize(cand.size());
    double sum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        const double w = std::exp(cand[i].first - max_v);
        probs[i] = w;
        sum += w;
    }
    const double denom = (known_full_sum > 0.0) ? known_full_sum : sum;
    if (!(denom > 0.0)) {
        return Status::error(StatusCode::InvalidArg, "all logits are -inf/NaN");
    }
    for (double& p : probs) p /= denom;

    size_t keep = cand.size();

    // 2. top_p: shifted-cumsum semantics (keep while cumulative prob before token <= top_p).
    if (cfg.top_p < 1.0) {
        if (cfg.top_p <= 0.0) {
            keep = 1;
        } else {
            double cum = 0.0;
            keep = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                if (keep > 0 && cum > cfg.top_p) break;
                cum += probs[i];
                ++keep;
            }
            if (keep == 0) keep = 1;
        }
    }

    // 3. min_p: prob >= min_p * max_prob.
    if (cfg.min_p > 0.0 && keep > 0) {
        const double threshold = cfg.min_p * probs[0];
        size_t kept_by_minp = 0;
        for (size_t i = 0; i < keep; ++i) {
            if (i == 0 || probs[i] >= threshold) ++kept_by_minp;
            else break;
        }
        if (kept_by_minp > 0) keep = kept_by_minp;
    }

    return finish_from_sparse(cand, probs, keep);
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
    if (!logits || n == 0) {
        out = SampleResult{};
        return Status::error(StatusCode::InvalidArg, "sampler requires non-empty logits");
    }
    if (Status st = validate_config(); !st) return st;
    const double u = (config_.temperature > 0.0) ? next_uniform() : 0.0;
    bool ignored_acc = false;
    return sample_impl(n, config_, history, history_len,
                       [logits](size_t i) -> double { return static_cast<double>(logits[i]); },
                       u, false, 0, ignored_acc, out);
}

Status Sampler::sample_bf16(const uint16_t* logits, size_t n,
                            const int32_t* history, size_t history_len,
                            SampleResult& out) {
    if (!logits || n == 0) {
        out = SampleResult{};
        return Status::error(StatusCode::InvalidArg, "sampler requires non-empty logits");
    }
    if (Status st = validate_config(); !st) return st;
    const double u = (config_.temperature > 0.0) ? next_uniform() : 0.0;
    bool ignored_acc = false;
    return sample_impl(n, config_, history, history_len,
                       [logits](size_t i) -> double { return static_cast<double>(bf16_bits_to_float(logits[i])); },
                       u, false, 0, ignored_acc, out);
}

Status Sampler::verify_draft_bf16(const uint16_t* logits, size_t n,
                                  const int32_t* history, size_t history_len,
                                  int32_t draft_token,
                                  bool& accepted_out,
                                  SampleResult& out) {
    accepted_out = false;
    if (!logits || n == 0) {
        out = SampleResult{};
        return Status::error(StatusCode::InvalidArg, "sampler requires non-empty logits");
    }
    if (Status st = validate_config(); !st) return st;
    const double u = (config_.temperature > 0.0) ? next_uniform() : 0.0;
    return sample_impl(n, config_, history, history_len,
                       [logits](size_t i) -> double { return static_cast<double>(bf16_bits_to_float(logits[i])); },
                       u, true, draft_token, accepted_out, out);
}

} // namespace loom
