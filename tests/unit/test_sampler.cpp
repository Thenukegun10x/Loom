#include "loom/sampler.hpp"
#include "loom/sampler_presets.hpp"

#include "test_framework.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace loom;

namespace {

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

uint32_t count_token(const std::vector<float>& logits, SamplerConfig cfg, size_t draws,
                     int32_t target, const std::vector<int32_t>& history = {}) {
    Sampler s(cfg);
    SampleResult r;
    uint32_t hits = 0;
    for (size_t i = 0; i < draws; ++i) {
        const Status st = s.sample(logits.data(), logits.size(),
                                   history.data(), history.size(), r);
        if (!st.is_ok()) {
            std::fprintf(stderr, "sample failed: %s\n", st.message.c_str());
            return 0;
        }
        if (r.token == target) ++hits;
    }
    return hits;
}

bool only_tokens(const std::vector<float>& logits, SamplerConfig cfg, size_t draws,
                 const std::vector<int32_t>& allowed) {
    Sampler s(cfg);
    SampleResult r;
    for (size_t i = 0; i < draws; ++i) {
        if (Status st = s.sample(logits.data(), logits.size(), nullptr, 0, r); !st) {
            std::fprintf(stderr, "sample failed: %s\n", st.message.c_str());
            return false;
        }
        bool ok = false;
        for (int32_t a : allowed) ok = ok || (r.token == a);
        if (!ok) {
            std::fprintf(stderr, "unexpected token %d\n", r.token);
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    // --- Greedy selection -------------------------------------------------
    {
        const float logits[] = {0.1f, 2.0f, 2.0f, -1.0f};
        SamplerConfig cfg;
        cfg.temperature = 0.0;
        Sampler s(cfg);
        SampleResult r;
        CHECK(s.sample(logits, 4, nullptr, 0, r).is_ok());
        CHECK(r.token == 1); // tie -> lowest id
        CHECK(r.logprob == 0.0);

        cfg.temperature = -3.0; // negative also greedy
        s.set_config(cfg);
        CHECK(s.sample(logits, 4, nullptr, 0, r).is_ok());
        CHECK(r.token == 1);

        cfg.temperature = 1.0;
        cfg.top_k = 1;
        s.set_config(cfg);
        const float logits2[] = {0.5f, 2.0f, 1.0f};
        CHECK(s.sample(logits2, 3, nullptr, 0, r).is_ok());
        CHECK(r.token == 1);
        CHECK(r.logprob == 0.0);

        cfg.top_k = 0;
        cfg.top_p = 0.0; // keep top-1 only
        s.set_config(cfg);
        CHECK(s.sample(logits2, 3, nullptr, 0, r).is_ok());
        CHECK(r.token == 1);
    }

    // --- Validation -------------------------------------------------------
    {
        const float logits[] = {1.0f, 0.0f};
        Sampler s;
        SampleResult r;
        CHECK(!s.sample(nullptr, 2, nullptr, 0, r).is_ok());
        CHECK(!s.sample(logits, 0, nullptr, 0, r).is_ok());

        SamplerConfig cfg;
        cfg.temperature = std::numeric_limits<double>::quiet_NaN();
        s.set_config(cfg);
        CHECK(!s.sample(logits, 2, nullptr, 0, r).is_ok());

        cfg = SamplerConfig{};
        cfg.top_p = -0.1;
        s.set_config(cfg);
        CHECK(!s.sample(logits, 2, nullptr, 0, r).is_ok());

        cfg = SamplerConfig{};
        cfg.min_p = 1.5;
        s.set_config(cfg);
        CHECK(!s.sample(logits, 2, nullptr, 0, r).is_ok());

        cfg = SamplerConfig{};
        cfg.repetition_penalty = 0.0;
        s.set_config(cfg);
        CHECK(!s.sample(logits, 2, nullptr, 0, r).is_ok());

        cfg = SamplerConfig{};
        cfg.repetition_penalty = -2.0;
        s.set_config(cfg);
        CHECK(!s.sample(logits, 2, nullptr, 0, r).is_ok());

        cfg = SamplerConfig{};
        s.set_config(cfg);
        const float neg_inf[] = {
            -std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity()};
        CHECK(!s.sample(neg_inf, 2, nullptr, 0, r).is_ok());
        const float nans[] = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::quiet_NaN()};
        CHECK(!s.sample(nans, 2, nullptr, 0, r).is_ok());
        // NaN entries are treated as -inf when other tokens are finite.
        const float mixed[] = {std::numeric_limits<float>::quiet_NaN(), 1.0f};
        cfg.temperature = 0.0;
        s.set_config(cfg);
        CHECK(s.sample(mixed, 2, nullptr, 0, r).is_ok());
        CHECK(r.token == 1);
    }

    // --- Repetition penalty ----------------------------------------------
    {
        SamplerConfig cfg;
        cfg.temperature = 0.0;
        cfg.repetition_penalty = 2.0;
        Sampler s(cfg);
        SampleResult r;

        const float logits[] = {2.0f, 1.5f, 1.0f};
        const std::vector<int32_t> hist = {0};
        CHECK(s.sample(logits, 3, hist.data(), hist.size(), r).is_ok());
        CHECK(r.token == 1); // 2.0/2 = 1.0 < 1.5

        const float neg[] = {-1.0f, -1.5f};
        CHECK(s.sample(neg, 2, hist.data(), hist.size(), r).is_ok());
        CHECK(r.token == 1); // -1.0*2 = -2.0 < -1.5

        // Duplicate history entries apply the penalty only once per token id.
        const float dup_logits[] = {8.0f, 3.0f};
        const std::vector<int32_t> dup_hist = {0, 0, 0};
        CHECK(s.sample(dup_logits, 2, dup_hist.data(), dup_hist.size(), r).is_ok());
        CHECK(r.token == 0); // 8/2 = 4 > 3 (a second penalty would give 2 < 3)

        // Out-of-range ids are ignored; empty history is a no-op.
        const std::vector<int32_t> oob = {-5, 99};
        CHECK(s.sample(dup_logits, 2, oob.data(), oob.size(), r).is_ok());
        CHECK(r.token == 0);
        CHECK(s.sample(dup_logits, 2, nullptr, 0, r).is_ok());
        CHECK(r.token == 0);
    }

    // --- Temperature ------------------------------------------------------
    {
        const std::vector<float> logits = {1.0f, 0.0f};
        SamplerConfig cfg;
        cfg.temperature = 0.01;
        CHECK(only_tokens(logits, cfg, 200, {0}));

        cfg.temperature = 100.0;
        const uint32_t c0 = count_token(logits, cfg, 2000, 0);
        const uint32_t c1 = count_token(logits, cfg, 2000, 1);
        CHECK(c0 + c1 == 2000u);
        CHECK(c0 > 850u && c0 < 1150u); // near uniform at high temperature
        CHECK(c1 > 850u && c1 < 1150u);
    }

    // --- top_k ------------------------------------------------------------
    {
        const std::vector<float> logits = {5.0f, 4.0f, 3.0f, 2.0f};
        SamplerConfig cfg;
        cfg.top_k = 2;
        CHECK(only_tokens(logits, cfg, 500, {0, 1}));
        CHECK(count_token(logits, cfg, 500, 1) > 10u);
        cfg.top_k = 100; // larger than vocab: no-op
        CHECK(count_token(logits, cfg, 100, 3) > 0u);
        cfg.top_k = -1; // disabled
        CHECK(count_token(logits, cfg, 100, 3) > 0u);
    }

    // --- top_p ------------------------------------------------------------
    {
        const std::vector<float> logits = {
            static_cast<float>(std::log(0.7)),
            static_cast<float>(std::log(0.2)),
            static_cast<float>(std::log(0.1))};
        SamplerConfig cfg;
        cfg.top_p = 0.5;
        CHECK(only_tokens(logits, cfg, 200, {0}));

        cfg.top_p = 0.8; // keeps 0.7 + 0.2
        CHECK(only_tokens(logits, cfg, 500, {0, 1}));
        CHECK(count_token(logits, cfg, 500, 1) > 10u);

        cfg.top_p = 0.95; // keeps all three
        CHECK(count_token(logits, cfg, 1000, 2) > 5u);

        cfg.top_p = 1.0; // disabled
        CHECK(count_token(logits, cfg, 1000, 2) > 5u);
    }

    // --- min_p ------------------------------------------------------------
    {
        const std::vector<float> logits = {
            static_cast<float>(std::log(0.7)),
            static_cast<float>(std::log(0.2)),
            static_cast<float>(std::log(0.1))};
        SamplerConfig cfg;
        cfg.min_p = 0.25; // threshold 0.175 -> keep tokens 0 and 1
        CHECK(only_tokens(logits, cfg, 500, {0, 1}));
        CHECK(count_token(logits, cfg, 500, 1) > 5u);

        cfg.min_p = 0.5; // threshold 0.35 -> token 0 only
        CHECK(only_tokens(logits, cfg, 200, {0}));

        cfg.min_p = 1.0; // only max probability token
        CHECK(only_tokens(logits, cfg, 200, {0}));
    }

    // --- logprobs ---------------------------------------------------------
    {
        const std::vector<float> logits = {0.0f, 0.0f};
        SamplerConfig cfg;
        cfg.seed = 12345;
        Sampler s(cfg);
        SampleResult r;
        CHECK(s.sample(logits.data(), logits.size(), nullptr, 0, r).is_ok());
        CHECK(r.token == 0 || r.token == 1);
        CHECK_NEAR(r.logprob, -std::log(2.0), 1e-12);

        const std::vector<float> biased = {2.0f, 0.0f};
        CHECK(s.sample(biased.data(), biased.size(), nullptr, 0, r).is_ok());
        const double p0 = 1.0 / (1.0 + std::exp(-2.0));
        const double expected = std::log(r.token == 0 ? p0 : (1.0 - p0));
        CHECK_NEAR(r.logprob, expected, 1e-9);

        // All probabilities filtered away by min_p -> deterministic top token.
        cfg.min_p = 1.0;
        s.set_config(cfg);
        CHECK(s.sample(biased.data(), biased.size(), nullptr, 0, r).is_ok());
        CHECK(r.token == 0);
        CHECK(r.logprob == 0.0);
    }

    // --- RNG determinism --------------------------------------------------
    {
        const std::vector<float> logits = {1.0f, 0.8f, 0.6f, 0.4f};
        SamplerConfig cfg;
        cfg.seed = 777;
        Sampler a(cfg), b(cfg);
        SampleResult ra, rb;
        for (int i = 0; i < 50; ++i) {
            CHECK(a.sample(logits.data(), logits.size(), nullptr, 0, ra).is_ok());
            CHECK(b.sample(logits.data(), logits.size(), nullptr, 0, rb).is_ok());
            CHECK(ra.token == rb.token);
            CHECK(ra.logprob == rb.logprob);
        }

        // Re-seeding reproduces the same stream from the start.
        std::vector<int32_t> first;
        Sampler c(cfg);
        for (int i = 0; i < 20; ++i) {
            CHECK(c.sample(logits.data(), logits.size(), nullptr, 0, ra).is_ok());
            first.push_back(ra.token);
        }
        c.seed(999);
        CHECK(c.config().seed == 999);
        SamplerConfig cfg2 = cfg;
        cfg2.seed = 999;
        Sampler d(cfg2);
        for (int i = 0; i < 20; ++i) {
            CHECK(c.sample(logits.data(), logits.size(), nullptr, 0, ra).is_ok());
            CHECK(d.sample(logits.data(), logits.size(), nullptr, 0, rb).is_ok());
            CHECK(ra.token == rb.token);
        }
        c.seed(777);
        for (int i = 0; i < 20; ++i) {
            CHECK(c.sample(logits.data(), logits.size(), nullptr, 0, ra).is_ok());
            CHECK(ra.token == first[static_cast<size_t>(i)]);
        }
    }

    // --- BF16 overload ----------------------------------------------------
    {
        const float vals[] = {0.0f, 2.0f, 1.0f};
        uint16_t bits[3];
        std::vector<float> back(3);
        for (int i = 0; i < 3; ++i) {
            bits[i] = f32_to_bf16_bits(vals[i]);
            uint32_t u = static_cast<uint32_t>(bits[i]) << 16;
            std::memcpy(&back[static_cast<size_t>(i)], &u, sizeof(float));
        }
        SamplerConfig cfg;
        cfg.seed = 42;
        cfg.temperature = 0.8;
        Sampler f(cfg), b(cfg);
        SampleResult rf, rb;
        for (int i = 0; i < 10; ++i) {
            CHECK(f.sample(back.data(), back.size(), nullptr, 0, rf).is_ok());
            CHECK(b.sample_bf16(bits, 3, nullptr, 0, rb).is_ok());
            CHECK(rf.token == rb.token);
            CHECK(rf.logprob == rb.logprob);
        }
        cfg.temperature = 0.0;
        Sampler g(cfg);
        SampleResult rg;
        CHECK(g.sample_bf16(bits, 3, nullptr, 0, rg).is_ok());
        CHECK(rg.token == 1);
        CHECK(!g.sample_bf16(nullptr, 3, nullptr, 0, rg).is_ok());
    }

    // --- Vendor sampler preset registry -----------------------------------
    {
        CHECK(!sampler_preset_registry().empty());

        const auto mcpm = lookup_sampling_preset("minicpm5-15b-a2.5b-int4-g32-rwht128", "");
        CHECK(mcpm.matched && mcpm.preset != nullptr);
        CHECK(mcpm.preset->name == "minicpm5");
        CHECK(mcpm.config.temperature == 1.0);
        CHECK(mcpm.config.top_p == 0.95);
        CHECK(mcpm.config.top_k == 0);

        // Arch fallback when file is renamed.
        const auto by_arch = lookup_sampling_preset("custom-quant-file", "minicpm5_moe");
        CHECK(by_arch.matched && by_arch.preset != nullptr && by_arch.preset->name == "minicpm5");

        // Dory2.0-4B official generation_config.json / model card defaults (temperature=1.0, top_p=0.95).
        const auto dory2 = lookup_sampling_preset("dory2.0-4b-int8", "dory2");
        CHECK(dory2.matched && dory2.preset != nullptr && dory2.preset->name == "dory2");
        CHECK(dory2.config.temperature == 1.0 && dory2.config.top_p == 0.95 &&
              dory2.config.top_k == 0 && dory2.config.min_p == 0.0 && dory2.config.repetition_penalty == 1.0);
        const auto dory2_arch = lookup_sampling_preset("custom-dory-file", "dory2");
        CHECK(dory2_arch.matched && dory2_arch.preset != nullptr && dory2_arch.preset->name == "dory2");

        // Zaya-1.5-8B official model card defaults (temperature=0.6, top_p=0.95).
        const auto zaya = lookup_sampling_preset("zaya-1.5-8b-mtp-int8", "zaya");
        CHECK(zaya.matched && zaya.preset != nullptr && zaya.preset->name == "zaya");
        CHECK(zaya.config.temperature == 0.6 && zaya.config.top_p == 0.95 && zaya.config.top_k == 0);

        // Case-insensitive + thinking vs non-thinking preset switching.
        const auto q3_t = lookup_sampling_preset("Qwen3-30B-A3B", "", 1);
        CHECK(q3_t.matched && q3_t.preset != nullptr && q3_t.preset->name == "qwen3");
        CHECK(q3_t.config.temperature == 0.6 && q3_t.config.top_p == 0.95 && q3_t.config.top_k == 20);
        const auto q3_nt = lookup_sampling_preset("Qwen3-30B-A3B", "", 0);
        CHECK(q3_nt.matched && q3_nt.config.temperature == 0.7 && q3_nt.config.top_p == 0.8 && q3_nt.config.top_k == 20);

        // Named lookup.
        const SamplingPreset* gemma = find_sampling_preset_by_name("GEMMA-3");
        CHECK(gemma != nullptr && gemma->default_cfg.temperature == 1.0 && gemma->default_cfg.top_k == 64);
        CHECK(find_sampling_preset_by_name("nonexistent-model") == nullptr);

        // Unknown model falls back cleanly with matched=false.
        const auto unk = lookup_sampling_preset("mystery-model-v99", "mystery_arch");
        CHECK(!unk.matched && unk.preset == nullptr);
        const SamplerConfig fb = fallback_sampling_config();
        CHECK(unk.config.temperature == fb.temperature && unk.config.top_p == fb.top_p);
    }

    // --- Exact speculative draft verification (verify_draft_bf16) ---------
    {
        // Logits [log(0.7), log(0.2), log(0.1)] -> exact probs 0.7, 0.2, 0.1.
        const uint16_t bits[3] = {
            f32_to_bf16_bits(std::log(0.7f)),
            f32_to_bf16_bits(std::log(0.2f)),
            f32_to_bf16_bits(std::log(0.1f)),
        };
        SamplerConfig cfg;
        cfg.temperature = 1.0;
        cfg.top_p = 1.0;
        cfg.seed = 123;
        Sampler s(cfg);
        constexpr int kDraws = 4000;
        int acc_cnt = 0;
        int hist[3] = {0, 0, 0};
        for (int i = 0; i < kDraws; ++i) {
            bool acc = false;
            SampleResult r;
            CHECK(s.verify_draft_bf16(bits, 3, nullptr, 0, /*draft_token=*/1, acc, r).is_ok());
            if (acc) {
                ++acc_cnt;
                CHECK(r.token == 1);
            }
            CHECK(r.token >= 0 && r.token < 3);
            hist[r.token] += 1;
        }
        // Draft token 1 must be accepted ~20% of the time, and total output must stay (0.7, 0.2, 0.1)!
        CHECK(std::fabs(static_cast<double>(acc_cnt) / kDraws - 0.20) < 0.03);
        CHECK(std::fabs(static_cast<double>(hist[0]) / kDraws - 0.70) < 0.03);
        CHECK(std::fabs(static_cast<double>(hist[1]) / kDraws - 0.20) < 0.03);
        CHECK(std::fabs(static_cast<double>(hist[2]) / kDraws - 0.10) < 0.03);

        // Same check with top_p=0.85 (nucleus keeps {0, 1}; token 2 dropped, draft token 2 always rejected).
        cfg.top_p = 0.85;
        s.set_config(cfg);
        for (int i = 0; i < 200; ++i) {
            bool acc = false;
            SampleResult r;
            CHECK(s.verify_draft_bf16(bits, 3, nullptr, 0, /*draft_token=*/2, acc, r).is_ok());
            CHECK(!acc && (r.token == 0 || r.token == 1));
        }
    }

    TEST_MAIN_END();
}
