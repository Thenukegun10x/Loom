#include "loom/stream_parser.hpp"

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

void test_stop_filter() {
    StopSequenceFilter f({"</s>", "\nUser:"});
    std::string out;
    check(!f.push("Hello ", out), "no stop on Hello ");
    check(out == "Hello ", "emits immediately when no partial prefix");
    out.clear();

    check(!f.push("world\nUs", out), "holds back partial stop prefix");
    check(out == "world", "emits safe prefix before partial stop");
    out.clear();

    check(!f.push("eful!", out), "false partial prefix recovers");
    check(out == "\nUseful!", "emits recovered buffered text");
    out.clear();

    check(f.push(" ok\nUser: trailing", out), "matches full stop sequence");
    check(out == " ok", "truncates text right at stop sequence");
    check(f.matched() && f.matched_stop() == "\nUser:", "reports matched stop string");

    f.reset();
    out.clear();
    check(!f.push("abc<", out), "holds back '<' for '</s>'");
    check(out == "abc", "emits 'abc'");
    out.clear();
    f.flush(out);
    check(out == "<", "flush emits unmatched tail");
}

void test_think_splitter() {
    ThinkStreamSplitter sp("<think>", "</think>");
    std::vector<StreamChunk> chunks;
    sp.push("Pre <thi", chunks);
    sp.push("nk>step 1</th", chunks);
    sp.push("ink>Final answer.", chunks);
    sp.flush(chunks);

    std::string text, reasoning;
    for (const auto& c : chunks) {
        if (c.channel == StreamChannel::Reasoning) reasoning += c.text;
        else text += c.text;
    }
    check(reasoning == "step 1", "extracted reasoning text cleanly");
    check(text == "Pre Final answer.", "extracted answer text without tag leaks");
    check(!sp.in_reasoning(), "exited reasoning state cleanly");
}

void test_utf8_stream_decoder() {
    // Minimal byte-level BPE tokenizer covering ASCII + UTF-8 bytes for 'é' (0xC3 0xA9).
    const char* tok_json = R"({
      "version": "1.0",
      "added_tokens": [
        {"id": 0, "content": "<s>", "special": true}
      ],
      "model": {
        "type": "BPE",
        "vocab": {
          "<s>": 0,
          "a": 1,
          "Ã": 2,
          "©": 3,
          "b": 4
        },
        "merges": []
      },
      "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
      "decoder": {"type": "ByteLevel"}
    })";
    Tokenizer tok;
    Status st = Tokenizer::from_json(tok_json, tok);
    check(st.is_ok(), "minimal tokenizer loads");
    if (!st.is_ok()) {
        std::fprintf(stderr, "  tokenizer error: %s\n", st.message.c_str());
        return;
    }
    Utf8StreamDecoder dec(tok, true);
    check(dec.push(0).empty(), "skips special token");
    check(dec.push(1) == "a", "emits ASCII 'a'");
    check(dec.push(2).empty(), "holds incomplete lead byte 0xC3");
    const std::string c2 = dec.push(3);
    check(c2 == "\xC3\xA9", "emits complete UTF-8 'é' on continuation byte");
    check(dec.push(4) == "b", "emits ASCII 'b'");
    check(dec.flush().empty(), "nothing left in flush");
}

} // namespace

int main() {
    test_stop_filter();
    test_think_splitter();
    test_utf8_stream_decoder();
    if (g_failures == 0) {
        std::printf("[test_stream_parser] ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[test_stream_parser] %d FAILURE(S)\n", g_failures);
    return 1;
}
