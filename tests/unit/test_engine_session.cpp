#include "loom/engine.hpp"
#include "loom/stream_parser.hpp"

#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

using namespace loom;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

std::vector<int32_t> encode_prompt(const LoomEngine& eng, const std::string& text) {
    std::vector<int32_t> ids;
    (void)eng.tokenizer().encode(text, ids, true);
    const int32_t bos = eng.model_config().bos_token_id;
    if (bos >= 0 && (ids.empty() || ids[0] != bos)) ids.insert(ids.begin(), bos);
    return ids;
}

} // namespace

int main(int argc, char** argv) {
    EngineConfig ecfg;
    ecfg.max_seq = 512;
    ecfg.chunk_size = 128;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) ecfg.model_path = argv[++i];
        else if (a == "--draft" && i + 1 < argc) ecfg.draft_model_path = argv[++i];
    }
    if (ecfg.model_path.empty()) {
        std::printf("[test_engine_session] SKIP (pass --model <path> [--draft <path>] to run GPU session test)\n");
        return 0;
    }

    std::unique_ptr<LoomEngine> eng;
    Status st = LoomEngine::create(ecfg, eng);
    if (!st) {
        std::fprintf(stderr, "[FAIL] LoomEngine::create: %s\n", st.message.c_str());
        return 1;
    }
    check(eng->has_tokenizer(), "loaded tokenizer");

    const auto p_base = encode_prompt(*eng, "The capital of France is Paris, a city known for its art, culture, and history. Paris is located in");
    const auto p_ext = encode_prompt(*eng, "The capital of France is Paris, a city known for its art, culture, and history. Paris is located in the northern");

    // 1. Cold greedy draft turn.
    GenerateRequest r1;
    r1.prompt_ids = p_base;
    r1.max_new_tokens = 24;
    r1.sampler.temperature = 0.0;
    r1.draft_mode = DraftMode::Auto;
    GenerateResult g1;
    st = eng->generate(r1, g1);
    check(st.is_ok(), "turn 1 ok");
    check(g1.cached_tokens == 0, "turn 1 cold cache (0 cached)");
    check(g1.used_draft == eng->has_draft(), "turn 1 used draft when available");
    check(g1.completion_tokens == 24, "turn 1 length 24");

    // 2. Shared-prefix turn (must hit in-VRAM KV cache and match fresh no-cache run!).
    GenerateRequest r2;
    r2.prompt_ids = p_ext;
    r2.max_new_tokens = 16;
    r2.sampler.temperature = 0.0;
    r2.draft_mode = DraftMode::Auto;
    r2.reuse_prefix = true;
    GenerateResult g2_cached;
    st = eng->generate(r2, g2_cached);
    check(st.is_ok(), "turn 2 cached ok");
    check(g2_cached.cached_tokens > 0 && g2_cached.cached_tokens < p_ext.size(), "turn 2 reused in-VRAM prefix");
    std::printf("[test_engine_session] turn 2 cached_tokens=%zu / %zu (prefill=%.1f ms)\n",
                g2_cached.cached_tokens, p_ext.size(), g2_cached.prefill_ms);

    r2.reuse_prefix = false;
    eng->clear_prefix_cache();
    GenerateResult g2_fresh;
    st = eng->generate(r2, g2_fresh);
    check(st.is_ok(), "turn 2 fresh ok");
    check(g2_fresh.cached_tokens == 0, "turn 2 fresh had 0 cached");
    check(g2_cached.generated_ids == g2_fresh.generated_ids, "prefix-reused output matches fresh output identically");

    // 3. Non-greedy sampled request with DraftMode::Auto -> uses DSpark speculative sampling!
    GenerateRequest r3;
    r3.prompt_ids = p_base;
    r3.max_new_tokens = 16;
    r3.sampler.temperature = 0.7;
    r3.sampler.top_p = 0.9;
    r3.sampler.seed = 42;
    r3.draft_mode = DraftMode::Auto;
    bool saw_non_zero_lp = false;
    Utf8StreamDecoder udec(eng->tokenizer(), true);
    std::string streamed;
    r3.on_token = [&](const TokenEvent& ev) {
        if (ev.logprob != 0.0) saw_non_zero_lp = true;
        streamed += udec.push(ev.token_id);
        return true;
    };
    GenerateResult g3;
    st = eng->generate(r3, g3);
    streamed += udec.flush();
    check(st.is_ok(), "turn 3 sampled ok");
    check(g3.used_draft == eng->has_draft(), "turn 3 used draft speculative sampling for temperature>0");
    check(saw_non_zero_lp, "turn 3 emitted non-zero logprobs");
    check(!streamed.empty(), "turn 3 streamed non-empty UTF-8 text");

    // 4. Greedy draft again right after sampled turn -> resets stale draft KV and matches turn 1!
    GenerateResult g4;
    st = eng->generate(r1, g4);
    check(st.is_ok(), "turn 4 greedy ok");
    check(g4.used_draft == eng->has_draft(), "turn 4 re-enabled draft");
    check(g4.generated_ids == g1.generated_ids, "turn 4 matches turn 1 identically after sampled turn");

    // 5. Mid-stream cancel via on_token returning false.
    GenerateRequest r5 = r1;
    r5.max_new_tokens = 32;
    size_t cb_count = 0;
    r5.on_token = [&](const TokenEvent&) {
        ++cb_count;
        return cb_count < 5;
    };
    GenerateResult g5;
    st = eng->generate(r5, g5);
    check(st.is_ok(), "turn 5 cancel returned ok status");
    check(g5.finish_reason == FinishReason::Cancelled, "turn 5 finish_reason == Cancelled");
    check(g5.completion_tokens == 5, "turn 5 stopped at exactly 5 tokens");

    // 6. Clean recovery after cancel + context overflow error check.
    GenerateResult g6;
    r1.max_new_tokens = 8;
    st = eng->generate(r1, g6);
    check(st.is_ok() && g6.completion_tokens == 8, "turn 6 recovered cleanly after cancel");

    GenerateRequest r_ovr = r1;
    r_ovr.max_new_tokens = static_cast<int32_t>(eng->max_seq() + 10);
    GenerateResult g_ovr;
    st = eng->generate(r_ovr, g_ovr);
    check(!st.is_ok() && st.code == StatusCode::InvalidArg, "overflow rejected cleanly with InvalidArg");

    if (g_failures == 0) {
        std::printf("[test_engine_session] ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[test_engine_session] %d FAILURE(S)\n", g_failures);
    return 1;
}
