#include "loom/tokenizer.hpp"

#include "test_framework.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

using namespace loom;

namespace {

std::vector<uint32_t> gpt2_byte_to_cp() {
    std::vector<bool> direct(256, false);
    auto mark = [&](int lo, int hi) {
        for (int b = lo; b <= hi; ++b) direct[static_cast<size_t>(b)] = true;
    };
    mark(0x21, 0x7E);
    mark(0xA1, 0xAC);
    mark(0xAE, 0xFF);
    std::vector<uint32_t> out(256);
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        out[static_cast<size_t>(b)] = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : extra++;
    }
    return out;
}

void append_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string cp_utf8(uint32_t cp) {
    std::string s;
    append_utf8(cp, s);
    return s;
}

std::string json_quote(std::string_view s) {
    std::string out = "\"";
    for (const char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (u < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(u));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string make_toy_tokenizer_json(
    const std::string& split_regex =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)") {
    const std::vector<uint32_t> cp = gpt2_byte_to_cp();
    std::map<std::string, int> vocab;
    vocab["<s>"] = 0;
    vocab["</s>"] = 1;
    vocab["<unk>"] = 2;
    vocab["<|tool|>"] = 3;
    vocab["<unused>"] = 4;

    for (int b = 0; b < 256; ++b) {
        vocab[cp_utf8(cp[static_cast<size_t>(b)])] = 100 + b;
    }
    const std::string gdot = cp_utf8(cp[32]); // 'Ġ'
    const int merged_base = 400;
    const std::vector<std::string> merged_tokens = {
        "he", "hel", "hell", "hello",
        gdot + "w", gdot + "wo", gdot + "wor", gdot + "worl", gdot + "world",
        "12", gdot + gdot, gdot + gdot + gdot, "1234", "34"
    };
    for (size_t i = 0; i < merged_tokens.size(); ++i) {
        vocab[merged_tokens[i]] = merged_base + static_cast<int>(i);
    }

    struct Merge { std::string a, b; };
    const std::vector<Merge> merges = {
        {"3", "4"},                           // higher priority than "1"+"2"
        {"h", "e"},
        {"he", "l"},
        {"hel", "l"},
        {"hell", "o"},
        {gdot, "w"},
        {gdot + "w", "o"},
        {gdot + "wo", "r"},
        {gdot + "wor", "l"},
        {gdot + "worl", "d"},
        {"1", "2"},
        {gdot, gdot},
        {gdot + gdot, gdot},
    };

    std::string j = "{";
    j += "\"version\":\"1.0\",\"truncation\":null,\"padding\":null,";
    j += "\"added_tokens\":[";
    const std::vector<std::tuple<int, std::string, bool>> added = {
        {0, "<s>", true}, {1, "</s>", true}, {2, "<unk>", true},
        {3, "<|tool|>", true}, {4, "<unused>", false}
    };
    for (size_t i = 0; i < added.size(); ++i) {
        const auto& [id, content, special] = added[i];
        if (i) j += ",";
        j += "{\"id\":" + std::to_string(id) + ",\"content\":" + json_quote(content) +
             ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":" +
             (special ? "true" : "false") + "}";
    }
    j += "],";
    j += "\"normalizer\":null,";
    j += "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[";
    j += "{\"type\":\"Split\",\"pattern\":{\"Regex\":" + json_quote(R"(\p{N}{1,3})") +
         "},\"behavior\":\"Isolated\",\"invert\":false},";
    j += "{\"type\":\"Split\",\"pattern\":{\"Regex\":" + json_quote(split_regex) +
         "},\"behavior\":\"Isolated\",\"invert\":false},";
    j += "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}";
    j += "]},";
    j += "\"post_processor\":{\"type\":\"TemplateProcessing\",\"single\":[";
    j += "{\"SpecialToken\":{\"id\":\"<s>\",\"ids\":[0],\"tokens\":[\"<s>\"]}},";
    j += "{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}],";
    j += "\"pair\":[{\"SpecialToken\":{\"id\":\"<s>\",\"ids\":[0],\"tokens\":[\"<s>\"]}},"
         "{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},"
         "{\"SpecialToken\":{\"id\":\"<s>\",\"ids\":[0],\"tokens\":[\"<s>\"]}},"
         "{\"Sequence\":{\"id\":\"B\",\"type_id\":1}}],";
    j += "\"special_tokens\":{\"<s>\":{\"id\":\"<s>\",\"ids\":[0],\"tokens\":[\"<s>\"]}}},";
    j += "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},";
    j += "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
         "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,";
    j += "\"vocab\":{";
    bool first = true;
    for (const auto& [tok, id] : vocab) {
        if (!first) j += ",";
        first = false;
        j += json_quote(tok) + ":" + std::to_string(id);
    }
    j += "},\"merges\":[";
    for (size_t i = 0; i < merges.size(); ++i) {
        if (i) j += ",";
        j += "[" + json_quote(merges[i].a) + "," + json_quote(merges[i].b) + "]";
    }
    j += "]}}";
    return j;
}

bool encode_is(const Tokenizer& tok, std::string_view text, bool add_special,
               const std::vector<int32_t>& expected) {
    std::vector<int32_t> ids;
    if (Status st = tok.encode(text, ids, add_special); !st) {
        std::fprintf(stderr, "encode failed: %s\n", st.message.c_str());
        return false;
    }
    if (ids != expected) {
        std::fprintf(stderr, "ids mismatch for %.*s\n  got     :", static_cast<int>(text.size()), text.data());
        for (int32_t id : ids) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n  expected:");
        for (int32_t id : expected) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
        return false;
    }
    return true;
}

std::string find_real_tokenizer() {
    const char* candidates[] = {
        "MiniCPM5-Raw/tokenizer.json",
        "../MiniCPM5-Raw/tokenizer.json",
        "../../MiniCPM5-Raw/tokenizer.json",
        "../../../MiniCPM5-Raw/tokenizer.json",
    };
    for (const char* p : candidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(p, ec)) return p;
    }
    return {};
}

} // namespace

int main() {
    Tokenizer tok;
    const std::string toy_json = make_toy_tokenizer_json();
    {
        Status st = Tokenizer::from_json(toy_json, tok);
        CHECK(st.is_ok());
        if (!st.is_ok()) std::fprintf(stderr, "toy load error: %s\n", st.message.c_str());
    }

    // Dory2 o200k-variant Split regex: single \p{N} digit, no contractions, [/\r\n]* punct tail.
    {
        const std::string dory2_regex =
            R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
        Tokenizer dtok;
        CHECK(Tokenizer::from_json(make_toy_tokenizer_json(dory2_regex), dtok).is_ok());
        CHECK(encode_is(dtok, "123", false, {149, 150, 151}));
        CHECK(encode_is(dtok, "hello world", false, {403, 408}));
    }

    const int32_t id_hello = tok.token_to_id("hello");
    const int32_t id_gdot = tok.token_to_id("\xC4\xA0");          // 'Ġ'
    const int32_t id_gworld = tok.token_to_id("\xC4\xA0world");   // 'Ġworld'
    const int32_t id_12 = tok.token_to_id("12");
    const int32_t id_3 = tok.token_to_id("3");
    const int32_t id_4 = tok.token_to_id("4");
    const int32_t id_34 = tok.token_to_id("34");
    CHECK(id_hello == 403);
    CHECK(id_gworld == 408);
    CHECK(id_12 == 409);
    CHECK(id_3 == 151);
    CHECK(id_4 == 152);
    CHECK(id_34 > 0);

    CHECK(tok.vocab_size() == 414u);
    CHECK(tok.model_type() == "BPE");
    CHECK(tok.id_to_token(403) != nullptr && *tok.id_to_token(403) == "hello");
    CHECK(tok.id_to_token(9999) == nullptr);
    CHECK(tok.is_special(0));
    CHECK(!tok.is_special(4));
    CHECK(tok.is_added(4));
    CHECK(!tok.is_added(403));

    // Basic BPE + pre-tokenization.
    CHECK(encode_is(tok, "hello world", true, {0, id_hello, id_gworld}));
    CHECK(encode_is(tok, "hello world", false, {id_hello, id_gworld}));
    CHECK(encode_is(tok, "hello  world", false, {id_hello, id_gdot, id_gworld}));
    CHECK(encode_is(tok, "", true, {0}));
    CHECK(encode_is(tok, "", false, {}));

    // Digit split \p{N}{1,3}: "1234" -> "123" + "4" chunks, so "3" and "4" are
    // never merged into the "34" token even though that merge has rank 0.
    {
        std::vector<int32_t> ids;
        CHECK(tok.encode("1234", ids, false).is_ok());
        CHECK(ids.size() == 3);
        if (ids.size() == 3) {
            CHECK(ids[0] == id_12);
            CHECK(ids[1] == id_3);
            CHECK(ids[2] == id_4);
            CHECK(std::find(ids.begin(), ids.end(), id_34) == ids.end());
        }
    }

    // Added tokens are matched before pre-tokenization; longest match wins.
    CHECK(encode_is(tok, "<s>hello</s>", false, {0, id_hello, 1}));
    CHECK(encode_is(tok, "<s>hello</s>", true, {0, 0, id_hello, 1}));
    CHECK(encode_is(tok, "a<|tool|>b", false, {tok.token_to_id("a"), 3, tok.token_to_id("b")}));
    CHECK(encode_is(tok, "<unused>", false, {4}));

    // Decode / skip_special_tokens.
    {
        std::string out;
        CHECK(tok.decode(std::vector<int32_t>{0, 4, id_hello, 1, 0}, out, false).is_ok());
        CHECK(out == "<s><unused>hello</s><s>");
        CHECK(tok.decode(std::vector<int32_t>{0, 4, id_hello, 1, 0}, out, true).is_ok());
        CHECK(out == "<unused>hello");
        CHECK(tok.decode(std::vector<int32_t>{999999, id_hello}, out, false).is_ok());
        CHECK(out == "hello");
    }

    // Round-trip across whitespace, contractions, unicode and emoji.
    {
        const std::vector<std::string> texts = {
            "hello world",
            "don't stop",
            "DON'T",
            "it's 3.14",
            "1234567",
            "  leading spaces",
            "a  b",
            " \n\n hi",
            "def foo():\n    return 1\n",
            "foo\r\nbar\tbaz",
            "你好，世界！123",
            "😀😀",
            "caf\xC3\xA9 \xC2\xA0x",
            "e\xCC\x81",
            "foo_bar",
            "x1234567y",
            "   ",
            "\xF0\x9F\x98\x80",                                               // 😀
            "\xF0\x9F\x98\x80\xF0\x9F\x98\x80",                               // 😀😀
            "a\xF0\x9F\x98\x80" "b",                                          // a😀b
            "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D"        // 👨‍👩‍👧‍👦
            "\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6",
            "\xF0\x9F\x8F\xB3\xEF\xB8\x8F\xE2\x80\x8D\xF0\x9F\x8C\x88",       // 🏳️‍🌈
            "\xF0\x9F\x87\xAB\xF0\x9F\x87\xB7",                               // 🇫🇷
            "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD",                               // 👍🏽
            "1\xEF\xB8\x8F\xE2\x83\xA3#\xEF\xB8\x8F\xE2\x83\xA3",            // 1️⃣#️⃣
            "\xF0\x9F\xA7\x91\xF0\x9F\x8F\xBD\xE2\x80\x8D\xF0\x9F\x92\xBB",   // 🧑🏽‍💻
            "\xE2\x9D\xA4\xEF\xB8\x8F\xE2\x80\x8D\xF0\x9F\x94\xA5",          // ❤️‍🔥
            "\xF0\x9F\x98\x80\xCC\x81",                                       // 😀 + combining acute
            "\xF0\x9F\x8F\xB4\xF3\xA0\x81\xA7\xF3\xA0\x81\xA2\xF3\xA0\x81\xA5"
            "\xF3\xA0\x81\xAE\xF3\xA0\x81\xA7\xF3\xA0\x81\xBF",               // 🏴󠁧󠁢󠁥󠁮󠁧󠁿
        };
        for (const std::string& text : texts) {
            std::vector<int32_t> ids_with_bos, ids_plain;
            CHECK(tok.encode(text, ids_with_bos, true).is_ok());
            CHECK(tok.encode(text, ids_plain, false).is_ok());
            CHECK(!ids_with_bos.empty() && ids_with_bos[0] == 0);
            CHECK(ids_with_bos.size() == ids_plain.size() + 1);
            if (ids_with_bos.size() == ids_plain.size() + 1) {
                CHECK(std::equal(ids_plain.begin(), ids_plain.end(), ids_with_bos.begin() + 1));
            }
            std::string decoded;
            CHECK(tok.decode(ids_plain, decoded, false).is_ok());
            CHECK(decoded == text);
        }
    }

    // Byte-level BPE must split multi-byte UTF-8 characters into per-byte
    // tokens and concatenate the bytes on decode (🐱 U+1F431 = F0 9F 90 B1).
    {
        std::vector<int32_t> ids;
        CHECK(tok.encode("\xF0\x9F\x90\xB1", ids, false).is_ok());
        CHECK(ids == std::vector<int32_t>({100 + 0xF0, 100 + 0x9F, 100 + 0x90, 100 + 0xB1}));
        std::string out;
        CHECK(tok.decode(ids, out, false).is_ok());
        CHECK(out == "\xF0\x9F\x90\xB1");
    }

    // Cache must not change results.
    {
        std::vector<int32_t> a, b;
        CHECK(tok.encode("hello world", a, false).is_ok());
        tok.clear_cache();
        CHECK(tok.encode("hello world", b, false).is_ok());
        CHECK(a == b);
    }

    // Unsupported / invalid documents are rejected cleanly.
    {
        Tokenizer bad;
        Status st = Tokenizer::from_json(R"({"model":{"type":"WordPiece","vocab":{}}})", bad);
        CHECK(!st.is_ok());
        CHECK(st.code == StatusCode::Unsupported);

        st = Tokenizer::from_json(
            R"({"normalizer":{"type":"Lowercase"},"model":{"type":"BPE","vocab":{}}})", bad);
        CHECK(!st.is_ok());
        CHECK(st.code == StatusCode::Unsupported);

        st = Tokenizer::from_json(
            R"({"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[a-z]+"},"behavior":"Isolated","invert":false}]},"model":{"type":"BPE","vocab":{}}})",
            bad);
        CHECK(!st.is_ok());
        CHECK(st.code == StatusCode::Unsupported);

        st = Tokenizer::from_json("{not json", bad);
        CHECK(!st.is_ok());

        // Suffix special tokens in TemplateProcessing.
        Tokenizer suffix;
        st = Tokenizer::from_json(
            R"({"added_tokens":[{"id":0,"content":"<s>","special":true},{"id":1,"content":"</s>","special":true}],)"
            R"("post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A"}},{"SpecialToken":{"id":"</s>"}}]},)"
            R"("pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},)"
            R"("decoder":{"type":"ByteLevel"},)"
            R"("model":{"type":"BPE","vocab":{"<s>":0,"</s>":1,"a":2,"b":3},"merges":[]}})",
            suffix);
        CHECK(st.is_ok());
        if (st.is_ok()) {
            std::vector<int32_t> ids;
            CHECK(suffix.encode("ab", ids, true).is_ok());
            CHECK(ids == std::vector<int32_t>({2, 3, 1}));
        }
    }

    // JSON \uXXXX surrogate pairs must decode to proper UTF-8 (emoji are
    // stored as UTF-16 surrogate pairs in some tokenizer.json writers).
    {
        Tokenizer emoji_tok;
        const Status st = Tokenizer::from_json(
            R"({"added_tokens":[{"id":1,"content":"\uD83D\uDE00!","special":true}],)"
            R"("model":{"type":"BPE","vocab":{"\uD83D\uDE00":0,"\uD83D\uDC31":2,"a":3},"merges":[]}})",
            emoji_tok);
        CHECK(st.is_ok());
        if (st.is_ok()) {
            CHECK(emoji_tok.vocab_size() == 4u);
            CHECK(emoji_tok.id_to_token(0) != nullptr && *emoji_tok.id_to_token(0) == "\xF0\x9F\x98\x80");
            CHECK(emoji_tok.id_to_token(1) != nullptr && *emoji_tok.id_to_token(1) == "\xF0\x9F\x98\x80!");
            CHECK(emoji_tok.id_to_token(2) != nullptr && *emoji_tok.id_to_token(2) == "\xF0\x9F\x90\xB1");
            CHECK(emoji_tok.is_special(1));
            std::vector<int32_t> ids;
            CHECK(emoji_tok.encode("\xF0\x9F\x98\x80!a", ids, false).is_ok());
            CHECK(ids == std::vector<int32_t>({1, 3}));
            std::string out;
            CHECK(emoji_tok.decode(std::vector<int32_t>{0, 2}, out, false).is_ok());
            CHECK(out == "\xF0\x9F\x98\x80\xF0\x9F\x90\xB1");
            CHECK(emoji_tok.decode(std::vector<int32_t>{1, 3}, out, true).is_ok());
            CHECK(out == "a");
        }
    }

    // Optional real MiniCPM5-Raw golden checks (skipped in CI where the
    // gitignored model directory is absent).
    {
        const std::string real_path = find_real_tokenizer();
        if (!real_path.empty()) {
            Tokenizer real;
            Status st = Tokenizer::load_file(real_path, real);
            CHECK(st.is_ok());
            if (!st.is_ok()) {
                std::fprintf(stderr, "real tokenizer load error: %s\n", st.message.c_str());
            } else {
                std::printf("real tokenizer: %s (vocab=%zu)\n", real_path.c_str(), real.vocab_size());
                CHECK(real.vocab_size() == 130560u);
                CHECK(real.token_to_id("<s>") == 0);
                CHECK(real.token_to_id("<|im_start|>") == 130072);
                CHECK(real.token_to_id("hello") == 59800);
                CHECK(real.id_to_token(130082) != nullptr && *real.id_to_token(130082) == "<unused_token_0>");
                CHECK(real.is_special(0) && !real.is_special(130082));

                CHECK(encode_is(real, "The capital of France is", true, {0, 608, 4894, 304, 6918, 357}));
                CHECK(encode_is(real, "Hello, world!", true, {0, 36417, 33, 1782, 22}));
                CHECK(encode_is(real, "I'm testing 12345 tokens \xF0\x9F\x98\x80", true,
                                {0, 62, 2077, 7961, 242, 5645, 1266, 30358, 78566, 244}));
                CHECK(encode_is(real, "  leading spaces", true, {0, 242, 5855, 9783}));
                CHECK(encode_is(real, "don't 1234567", true, {0, 17413, 728, 242, 5645, 12740, 44}));
                CHECK(encode_is(real, "def foo():\n    return 1\n", true,
                                {0, 3375, 101601, 34692, 394, 2021, 242, 38, 220}));
                CHECK(encode_is(real, "\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C\xEF\xBC\x81" "123", true,
                                {0, 75828, 68572, 1398, 5645}));
                CHECK(encode_is(real, "", true, {0}));
                CHECK(encode_is(real, "a  b", true, {0, 86, 242, 302}));
                CHECK(encode_is(real, "x1234567y", true, {0, 109, 5645, 12740, 44, 110}));
                CHECK(encode_is(real, "foo_bar", true, {0, 53038, 97270}));
                CHECK(encode_is(real, "\xF0\x9F\x98\x80\xF0\x9F\x98\x80", true, {0, 59560, 244, 59560, 244}));
                CHECK(encode_is(real, "\xF0\x9F\x98\x80", true, {0, 59560, 244}));
                CHECK(encode_is(real, "\xF0\x9F\x98\x80", false, {59560, 244}));
                CHECK(encode_is(real, "a\xF0\x9F\x98\x80" "b", true, {0, 86, 59560, 244, 87}));
                CHECK(encode_is(real,
                                "I \xE2\x9D\xA4\xEF\xB8\x8F Paris 12345 \xF0\x9F\x98\x80!", true,
                                {0, 62, 3729, 273, 119, 45323, 8181, 242, 5645, 1266, 78566, 244, 22}));
                // ZWJ family + keycap; every byte of multi-byte code points
                // must merge only inside the same (post-split) pre-token.
                CHECK(encode_is(real,
                                "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D"
                                "\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6 family "
                                "2\xEF\xB8\x8F\xE2\x83\xA3 kids", true,
                                {0, 69111, 123, 378, 257, 69111, 124, 378, 257, 69111, 122,
                                 378, 257, 69111, 121, 2662, 242, 39, 45323, 180, 247, 118, 9883}));
                CHECK(encode_is(real, "\xF0\x9F\x8F\xB3\xEF\xB8\x8F\xE2\x80\x8D\xF0\x9F\x8C\x88", true,
                                {0, 122675, 133, 45323, 378, 257, 123765, 252}));
                CHECK(encode_is(real,
                                "\xF0\x9F\x87\xAB\xF0\x9F\x87\xB7\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8", true,
                                {0, 13922, 251, 126, 13922, 251, 137, 13922, 251, 140, 13922, 251, 138}));
                CHECK(encode_is(real, "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD", true,
                                {0, 69111, 257, 122675, 143}));
                CHECK(encode_is(real, "1\xEF\xB8\x8F\xE2\x83\xA3#\xEF\xB8\x8F\xE2\x83\xA3", true,
                                {0, 38, 45323, 180, 247, 118, 24, 45323, 180, 247, 118}));
                CHECK(encode_is(real,
                                "\xF0\x9F\xA7\x91\xF0\x9F\x8F\xBD\xE2\x80\x8D\xF0\x9F\x92\xBB", true,
                                {0, 13922, 122, 261, 122675, 143, 378, 257, 76988, 141}));
                CHECK(encode_is(real,
                                "\xE2\x9D\xA4\xEF\xB8\x8F\xE2\x80\x8D\xF0\x9F\x94\xA5", true,
                                {0, 76111, 119, 45323, 378, 257, 13922, 264, 120}));
                CHECK(encode_is(real, "\xF0\x9F\x98\x80\xCC\x81", true, {0, 59560, 244, 94139}));
                CHECK(encode_is(real, " \n\n hi", true, {0, 1974, 220, 37463}));
                CHECK(encode_is(real, "<s>Hello</s>", true, {0, 0, 36417, 1}));
                CHECK(encode_is(real, "a<s>b", true, {0, 86, 0, 87}));
                CHECK(encode_is(real, "Hello", false, {36417}));
                CHECK(encode_is(real, "DON'T", true, {0, 62001, 10528}));
                CHECK(encode_is(real, "it's 3.14", true, {0, 295, 468, 242, 40, 35, 739}));
                CHECK(encode_is(real, "a\r\nb", true, {0, 86, 223, 220, 87}));
                CHECK(encode_is(real, "   ", true, {0, 394}));
                CHECK(encode_is(real, "\xC2\xA0x", true, {0, 18256, 109}));
                CHECK(encode_is(real, "e\xCC\x81", true, {0, 90, 94139}));
                CHECK(encode_is(real, "foo\nbar", true, {0, 53038, 220, 2050}));
                CHECK(encode_is(real, "x\ty", true, {0, 109, 219, 110}));
                CHECK(encode_is(real, "<|im_start|>", true, {0, 130072}));
                CHECK(encode_is(real, "<unused_token_0>", false, {130082}));

                std::string out;
                CHECK(real.decode(std::vector<int32_t>{0, 130082, 36417, 1, 130082}, out, true).is_ok());
                CHECK(out == "<unused_token_0>Hello<unused_token_0>");
                CHECK(real.decode(std::vector<int32_t>{0, 130082, 36417, 1, 130082}, out, false).is_ok());
                CHECK(out == "<s><unused_token_0>Hello</s><unused_token_0>");
            }
        }
    }

    TEST_MAIN_END();
}
