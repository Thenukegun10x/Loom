#include "loom/tokenizer.hpp"

#include "io/loom_json.hpp"
#include "text/unicode_tables.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace loom {
namespace {

using io_internal::JsonObject;
using io_internal::JsonParser;
using io_internal::JsonValue;

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------

struct Utf8Char {
    uint32_t cp = 0;
    uint8_t len = 1;
};

Utf8Char decode_utf8(std::string_view s, size_t pos) {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    const unsigned char b0 = p[pos];
    if (b0 < 0x80) return {b0, 1};
    uint8_t need = 0;
    uint32_t cp = 0;
    if ((b0 & 0xE0) == 0xC0) { need = 2; cp = b0 & 0x1Fu; }
    else if ((b0 & 0xF0) == 0xE0) { need = 3; cp = b0 & 0x0Fu; }
    else if ((b0 & 0xF8) == 0xF0) { need = 4; cp = b0 & 0x07u; }
    else return {0xFFFDu, 1};
    if (pos + need > n) return {0xFFFDu, 1};
    for (uint8_t k = 1; k < need; ++k) {
        const unsigned char b = p[pos + k];
        if ((b & 0xC0) != 0x80) return {0xFFFDu, 1};
        cp = (cp << 6) | (b & 0x3Fu);
    }
    if (need == 2 && cp < 0x80) return {0xFFFDu, 1};
    if (need == 3 && cp < 0x800) return {0xFFFDu, 1};
    if (need == 4 && cp < 0x10000) return {0xFFFDu, 1};
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return {0xFFFDu, 1};
    return {cp, need};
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

struct CpSpan {
    uint32_t cp = 0;
    uint32_t off = 0; // byte offset into the string
    uint32_t len = 0; // byte length
};

std::vector<CpSpan> codepoints_of(std::string_view s) {
    std::vector<CpSpan> out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        const Utf8Char c = decode_utf8(s, pos);
        out.push_back(CpSpan{c.cp, static_cast<uint32_t>(pos), static_cast<uint32_t>(c.len)});
        pos += c.len;
    }
    return out;
}

bool is_letter(uint32_t cp) { return text_internal::is_unicode_letter(cp); }
bool is_number(uint32_t cp) { return text_internal::is_unicode_number(cp); }
bool is_ws(uint32_t cp) { return text_internal::is_unicode_whitespace(cp); }
bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }

uint32_t ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? cp + 32u : cp;
}

// ---------------------------------------------------------------------------
// GPT-2 byte <-> unicode mapping
// ---------------------------------------------------------------------------

struct ByteLevelTables {
    std::array<uint32_t, 256> byte_to_cp{};
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    ByteLevelTables() {
        std::array<bool, 256> direct{};
        auto mark = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b) direct[static_cast<size_t>(b)] = true;
        };
        mark(0x21, 0x7E);
        mark(0xA1, 0xAC);
        mark(0xAE, 0xFF);
        uint32_t extra = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? b : extra++;
            byte_to_cp[b] = cp;
            cp_to_byte.emplace(cp, static_cast<uint8_t>(b));
        }
    }
};

const ByteLevelTables& byte_tables() {
    static const ByteLevelTables tables;
    return tables;
}

std::string byte_level_encode(std::string_view raw) {
    const auto& t = byte_tables();
    std::string out;
    out.reserve(raw.size() * 2);
    for (const char ch : raw) {
        append_utf8(t.byte_to_cp[static_cast<unsigned char>(ch)], out);
    }
    return out;
}

std::string byte_level_decode_token(std::string_view tok) {
    const auto& t = byte_tables();
    std::string out;
    out.reserve(tok.size());
    size_t pos = 0;
    while (pos < tok.size()) {
        const Utf8Char c = decode_utf8(tok, pos);
        const auto it = t.cp_to_byte.find(c.cp);
        if (it != t.cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(tok.substr(pos, c.len));
        }
        pos += c.len;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Split pre-tokenizer (GPT-2 / Llama-3 / Qwen2 / MiniCPM regex families)
// ---------------------------------------------------------------------------

enum class SplitKind {
    Digits1to3,
    Gpt2Regex,
    Llama3Regex,  // \p{N}{1,3} numeric alternative
    LlamaPlusRegex, // \p{N}+ (MiniCPM5)
    Qwen2Regex,   // single \p{N}
    O200kRegex,   // OpenAI o200k / Inkling-2-Mini (upper/lower split + \p{N}{1,3})
    Dory2Regex,   // NVIDIA Dory2 o200k variant (no contractions, single \p{N}, [/\\r\\n]* punct tail)
};

enum class DelimBehavior {
    Removed,
    Isolated,
    MergedPrevious,
    MergedNext,
    Contiguous,
};

struct RegexSpec {
    bool contraction_alt = true;       // (?i:'s|'t|...) alternative
    bool ci_contractions = true;
    bool letter_optional_class = true; // [^\r\n\p{L}\p{N}]?\p{L}+ vs " ?\p{L}+"
    enum class NumMode { Plus, OneToThree, Single } num_mode = NumMode::Plus;
    bool num_optional_space = false;
    bool punct_trailing_newlines = true;
    bool punct_trailing_slash = false; // [/\r\n]* tail on punctuation
    bool newline_alt = true;           // \s*[\r\n]+ alternative
    bool o200k = false;
    bool o200k_contractions = true;    // optional contraction suffix on o200k letter words
};

RegexSpec spec_for(SplitKind kind) {
    RegexSpec s;
    switch (kind) {
    case SplitKind::Gpt2Regex:
        s.ci_contractions = false;
        s.letter_optional_class = false;
        s.num_mode = RegexSpec::NumMode::Plus;
        s.num_optional_space = true;
        s.punct_trailing_newlines = false;
        s.newline_alt = false;
        break;
    case SplitKind::Llama3Regex:
        s.num_mode = RegexSpec::NumMode::OneToThree;
        break;
    case SplitKind::LlamaPlusRegex:
        s.num_mode = RegexSpec::NumMode::Plus;
        break;
    case SplitKind::Qwen2Regex:
        s.num_mode = RegexSpec::NumMode::Single;
        break;
    case SplitKind::O200kRegex:
        s.num_mode = RegexSpec::NumMode::OneToThree;
        s.o200k = true;
        break;
    case SplitKind::Dory2Regex:
        s.contraction_alt = false;
        s.num_mode = RegexSpec::NumMode::Single;
        s.punct_trailing_slash = true;
        s.o200k = true;
        s.o200k_contractions = false;
        break;
    case SplitKind::Digits1to3:
        break;
    }
    return s;
}

bool contraction_match(const std::vector<CpSpan>& v, size_t i, bool ci) {
    const size_t n = v.size();
    if (v[i].cp != '\'' || i + 1 >= n) return false;
    auto eq = [&](size_t idx, char c) {
        uint32_t cp = v[idx].cp;
        if (ci) cp = ascii_lower(cp);
        return cp == static_cast<uint32_t>(c);
    };
    if (i + 2 < n) {
        if ((eq(i + 1, 'r') && eq(i + 2, 'e')) ||
            (eq(i + 1, 'v') && eq(i + 2, 'e')) ||
            (eq(i + 1, 'l') && eq(i + 2, 'l'))) {
            return true;
        }
    }
    return eq(i + 1, 's') || eq(i + 1, 't') || eq(i + 1, 'm') || eq(i + 1, 'd');
}

size_t contraction_len(const std::vector<CpSpan>& v, size_t i, bool ci) {
    if (!contraction_match(v, i, ci)) return 0;
    const size_t n = v.size();
    auto eq = [&](size_t idx, char c) {
        uint32_t cp = v[idx].cp;
        if (ci) cp = ascii_lower(cp);
        return cp == static_cast<uint32_t>(c);
    };
    if (i + 2 < n &&
        ((eq(i + 1, 'r') && eq(i + 2, 'e')) ||
         (eq(i + 1, 'v') && eq(i + 2, 'e')) ||
         (eq(i + 1, 'l') && eq(i + 2, 'l')))) {
        return 3;
    }
    return 2;
}

size_t match_at(const std::vector<CpSpan>& v, size_t i, const RegexSpec& spec) {
    const size_t n = v.size();
    const uint32_t cp = v[i].cp;

    // 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (spec.contraction_alt && (spec.ci_contractions || cp == '\'')) {
        const size_t m = contraction_len(v, i, spec.ci_contractions);
        if (m != 0) return m;
    }

    // 2. Letter word: o200k upper/lower split, [^\r\n\p{L}\p{N}]?\p{L}+ (Llama), or " ?\p{L}+" (GPT-2)
    if (spec.o200k) {
        auto is_upper = [](uint32_t c) { return c >= 'A' && c <= 'Z'; };
        auto is_lower = [](uint32_t c) { return (c >= 'a' && c <= 'z') || (is_letter(c) && !(c >= 'A' && c <= 'Z')); };
        auto is_mark = [](uint32_t c) { return text_internal::is_unicode_mark(c); };
        auto is_opt_pre = [](uint32_t c) { return !is_crlf(c) && !is_letter(c) && !is_number(c); };
        // Try both alternatives (lower-ended first, then upper-ended), with optional contraction suffix.
        for (int alt = 0; alt < 2; ++alt) {
            size_t j = i;
            if (j < n && is_opt_pre(v[j].cp)) ++j;
            if (alt == 0) {
                while (j < n && (is_upper(v[j].cp) || is_mark(v[j].cp))) ++j;
                const size_t body_start = j;
                while (j < n && (is_lower(v[j].cp) || is_mark(v[j].cp))) ++j;
                if (j > body_start) {
                    if (spec.o200k_contractions && j < n) j += contraction_len(v, j, true);
                    return j - i;
                }
            } else {
                const size_t body_start = j;
                while (j < n && (is_upper(v[j].cp) || is_mark(v[j].cp))) ++j;
                if (j > body_start) {
                    while (j < n && (is_lower(v[j].cp) || is_mark(v[j].cp))) ++j;
                    if (spec.o200k_contractions && j < n) j += contraction_len(v, j, true);
                    return j - i;
                }
            }
        }
    } else {
        size_t j = i;
        if (!is_letter(v[j].cp)) {
            if (spec.letter_optional_class) {
                if (is_crlf(v[j].cp) || is_letter(v[j].cp) || is_number(v[j].cp)) {
                    j = n; // fail
                } else {
                    ++j;
                }
            } else if (v[j].cp == ' ') {
                ++j;
            } else {
                j = n; // fail
            }
        }
        if (j < n && is_letter(v[j].cp)) {
            while (j < n && is_letter(v[j].cp)) ++j;
            return j - i;
        }
    }

    // 3. Numbers
    {
        size_t j = i;
        if (spec.num_optional_space && v[j].cp == ' ') ++j;
        if (j < n && is_number(v[j].cp)) {
            if (spec.num_mode == RegexSpec::NumMode::Single) {
                ++j;
            } else if (spec.num_mode == RegexSpec::NumMode::OneToThree) {
                size_t took = 0;
                while (j < n && took < 3 && is_number(v[j].cp)) { ++j; ++took; }
            } else {
                while (j < n && is_number(v[j].cp)) ++j;
            }
            return j - i;
        }
    }

    // 4. Punctuation: " ?[^\s\p{L}\p{N}]+[\r\n]*"
    {
        size_t j = i;
        if (v[j].cp == ' ') ++j;
        if (j < n) {
            const uint32_t c = v[j].cp;
            if (!is_ws(c) && !is_letter(c) && !is_number(c)) {
                while (j < n) {
                    const uint32_t x = v[j].cp;
                    if (is_ws(x) || is_letter(x) || is_number(x)) break;
                    ++j;
                }
                if (spec.punct_trailing_newlines) {
                    while (j < n && (is_crlf(v[j].cp) || (spec.punct_trailing_slash && v[j].cp == '/'))) ++j;
                }
                return j - i;
            }
        }
    }

    // 5. \s*[\r\n]+
    if (spec.newline_alt && is_ws(cp)) {
        size_t e = i;
        while (e < n && is_ws(v[e].cp)) ++e;
        // Greedy \s* backtracks to the last CR/LF inside the whitespace run.
        for (size_t p = e; p > i; --p) {
            if (is_crlf(v[p - 1].cp)) {
                size_t end = p - 1;
                while (end < e && is_crlf(v[end].cp)) ++end;
                return end - i;
            }
        }
    }

    // 6. \s+(?!\S)
    if (is_ws(cp)) {
        size_t e = i;
        while (e < n && is_ws(v[e].cp)) ++e;
        if (e == n) return e - i;
        // Next char is non-whitespace (\S). Greedy needs one-char backtrack so
        // the lookahead sees whitespace instead of \S.
        if (e - i >= 2) return (e - i) - 1;
    }

    // 7. \s+
    if (is_ws(cp)) {
        size_t e = i;
        while (e < n && is_ws(v[e].cp)) ++e;
        return e - i;
    }

    return 0;
}

size_t digits_match(std::string_view s, size_t byte_pos) {
    size_t pos = byte_pos;
    size_t count = 0;
    while (pos < s.size() && count < 3) {
        const Utf8Char c = decode_utf8(s, pos);
        if (!is_number(c.cp)) break;
        pos += c.len;
        ++count;
    }
    return count == 0 ? 0 : pos - byte_pos;
}

std::vector<std::string> split_piece(std::string_view piece, SplitKind kind) {
    std::vector<std::string> out;
    if (piece.empty()) return out;
    if (kind == SplitKind::Digits1to3) {
        size_t pos = 0;
        size_t gap_start = 0;
        while (pos < piece.size()) {
            const size_t m = digits_match(piece, pos);
            if (m != 0) {
                if (pos > gap_start) out.emplace_back(piece.substr(gap_start, pos - gap_start));
                out.emplace_back(piece.substr(pos, m));
                pos += m;
                gap_start = pos;
            } else {
                pos += decode_utf8(piece, pos).len;
            }
        }
        if (gap_start < piece.size()) out.emplace_back(piece.substr(gap_start));
        return out;
    }

    const RegexSpec spec = spec_for(kind);
    const std::vector<CpSpan> v = codepoints_of(piece);
    size_t i = 0;
    size_t gap_start = 0; // index into v
    while (i < v.size()) {
        const size_t m = match_at(v, i, spec);
        if (m != 0) {
            if (i > gap_start) {
                const size_t off = v[gap_start].off;
                const size_t end = v[i].off;
                out.emplace_back(piece.substr(off, end - off));
            }
            const size_t off = v[i].off;
            const size_t end = (i + m < v.size()) ? v[i + m].off : piece.size();
            out.emplace_back(piece.substr(off, end - off));
            i += m;
            gap_start = i;
        } else {
            ++i;
        }
    }
    if (gap_start < v.size()) {
        const size_t off = v[gap_start].off;
        out.emplace_back(piece.substr(off, piece.size() - off));
    }
    return out;
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

const JsonValue* get_member(const JsonValue& obj, const char* key) {
    return obj.is_object() ? obj.get(key) : nullptr;
}

bool as_string(const JsonValue* v, std::string_view& out) {
    if (!v || !v->is_string()) return false;
    out = std::get<std::string>(v->v);
    return true;
}

bool as_bool(const JsonValue* v, bool fallback) {
    if (!v || !v->is_bool()) return fallback;
    return std::get<bool>(v->v);
}

bool as_i64(const JsonValue* v, int64_t& out) {
    if (!v || !v->is_number()) return false;
    const double d = std::get<double>(v->v);
    if (!std::isfinite(d) || std::floor(d) != d || d < -9007199254740992.0 || d > 9007199254740992.0) {
        return false;
    }
    out = static_cast<int64_t>(d);
    return true;
}

std::string json_snippet(std::string_view s, size_t max_len = 80) {
    if (s.size() <= max_len) return std::string(s);
    return std::string(s.substr(0, max_len)) + "...";
}

// ---------------------------------------------------------------------------
// Tokenizer implementation
// ---------------------------------------------------------------------------

enum class PreOpKind { Split, ByteLevelMap, LiteralSplit };

struct PreOp {
    PreOpKind kind = PreOpKind::Split;
    SplitKind split = SplitKind::Digits1to3;
    std::string literal;
    DelimBehavior delim = DelimBehavior::Isolated;
};

// Split on a literal delimiter with the requested HuggingFace Split behavior.
std::vector<std::string> split_literal(std::string_view piece, std::string_view delim,
                                       DelimBehavior behavior) {
    std::vector<std::string> out;
    if (piece.empty()) return out;
    if (delim.empty()) {
        out.emplace_back(piece);
        return out;
    }
    size_t pos = 0;
    if (behavior == DelimBehavior::MergedNext) {
        // Leading text before the first delimiter stays on its own.
        const size_t first = piece.find(delim, 0);
        if (first == std::string_view::npos) {
            out.emplace_back(piece);
            return out;
        }
        if (first > 0) out.emplace_back(piece.substr(0, first));
        pos = first;
        while (pos < piece.size()) {
            if (piece.compare(pos, delim.size(), delim) == 0) {
                const size_t next_pos = pos + delim.size();
                const size_t next_delim = piece.find(delim, next_pos);
                const size_t end = (next_delim == std::string_view::npos) ? piece.size() : next_delim;
                std::string part(delim);
                part.append(piece.substr(next_pos, end - next_pos));
                out.push_back(std::move(part));
                pos = end;
            } else {
                const size_t next_delim = piece.find(delim, pos);
                const size_t end = (next_delim == std::string_view::npos) ? piece.size() : next_delim;
                out.emplace_back(piece.substr(pos, end - pos));
                pos = end;
            }
        }
        return out;
    }
    if (behavior == DelimBehavior::Contiguous) {
        while (pos < piece.size()) {
            if (piece.compare(pos, delim.size(), delim) == 0) {
                size_t end = pos + delim.size();
                while (end < piece.size() && piece.compare(end, delim.size(), delim) == 0) end += delim.size();
                out.emplace_back(piece.substr(pos, end - pos));
                pos = end;
            } else {
                const size_t next_delim = piece.find(delim, pos);
                const size_t end = (next_delim == std::string_view::npos) ? piece.size() : next_delim;
                out.emplace_back(piece.substr(pos, end - pos));
                pos = end;
            }
        }
        return out;
    }
    if (behavior == DelimBehavior::MergedPrevious) {
        while (pos < piece.size()) {
            const size_t next_delim = piece.find(delim, pos);
            if (next_delim == std::string_view::npos) {
                out.emplace_back(piece.substr(pos));
                break;
            }
            const size_t end = next_delim + delim.size();
            out.emplace_back(piece.substr(pos, end - pos));
            pos = end;
        }
        return out;
    }
    // Removed / Isolated.
    while (pos < piece.size()) {
        const size_t next_delim = piece.find(delim, pos);
        if (next_delim == std::string_view::npos) {
            out.emplace_back(piece.substr(pos));
            break;
        }
        if (next_delim > pos) out.emplace_back(piece.substr(pos, next_delim - pos));
        if (behavior == DelimBehavior::Isolated) out.emplace_back(delim);
        pos = next_delim + delim.size();
    }
    return out;
}

struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
    bool lstrip = false;
    bool rstrip = false;
    bool single_word = false;
};

struct TrieNode {
    std::vector<std::pair<uint8_t, int32_t>> next;
    int32_t added_index = -1; // index into Impl::added
};

} // namespace

struct Tokenizer::Impl {
    std::string model_type = "BPE";
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, uint32_t> merge_ranks; // "a\xFFb" -> rank
    std::vector<std::string> id_to_token;
    std::vector<uint8_t> id_present;
    std::vector<uint8_t> is_special;
    std::vector<uint8_t> is_added;

    std::vector<AddedToken> added;
    std::vector<TrieNode> trie;
    int32_t unk_id = -1;
    bool ignore_merges = false;
    bool add_prefix_space = false;
    bool has_byte_level_map = false;
    bool byte_fallback = false;
    bool fuse_unk = false;
    std::array<int32_t, 256> byte_fallback_ids{};
    std::vector<std::pair<std::string, std::string>> normalizer_replacements;
    bool decode_byte_level = false;
    bool decode_byte_fallback = false;
    std::vector<std::pair<std::string, std::string>> decoder_replacements;
    std::vector<PreOp> ops;
    std::vector<int32_t> template_prefix;
    std::vector<int32_t> template_suffix;
    bool template_has_sequence = false;

    mutable std::mutex cache_mu;
    mutable std::unordered_map<std::string, std::vector<int32_t>> cache;

    void ensure_id(int32_t id) {
        if (id < 0) return;
        const size_t need = static_cast<size_t>(id) + 1u;
        if (id_to_token.size() < need) {
            id_to_token.resize(need);
            id_present.resize(need, 0);
            is_special.resize(need, 0);
            is_added.resize(need, 0);
        }
    }

    size_t size() const { return id_to_token.size(); }

    int32_t lookup_id(std::string_view tok) const {
        const auto it = vocab.find(std::string(tok));
        if (it != vocab.end()) return it->second;
        for (const AddedToken& a : added) {
            if (a.content == tok) return a.id;
        }
        return -1;
    }

    Status parse_byte_level(const JsonValue& v, bool allow_internal_regex) {
        const bool use_regex = as_bool(get_member(v, "use_regex"), true);
        const bool prefix_space = as_bool(get_member(v, "add_prefix_space"), false);
        if (allow_internal_regex && use_regex) {
            ops.push_back(PreOp{PreOpKind::Split, SplitKind::Gpt2Regex, std::string(), DelimBehavior::Isolated});
        }
        ops.push_back(PreOp{PreOpKind::ByteLevelMap, SplitKind::Digits1to3, std::string(), DelimBehavior::Isolated});
        has_byte_level_map = true;
        if (prefix_space) add_prefix_space = true;
        return Status::ok();
    }

    Status parse_normalizer(const JsonValue* v) {
        if (!v || v->is_null()) return Status::ok();
        if (!v->is_object()) {
            return Status::error(StatusCode::VerifyFailed, "normalizer must be an object or null");
        }
        std::string_view type;
        if (!as_string(get_member(*v, "type"), type)) {
            return Status::error(StatusCode::VerifyFailed, "normalizer missing type");
        }
        if (type == "Sequence") {
            const JsonValue* seq_v = get_member(*v, "normalizers");
            if (!seq_v || !seq_v->is_array()) {
                return Status::error(StatusCode::VerifyFailed, "normalizer Sequence missing normalizers array");
            }
            for (const JsonValue& child : std::get<io_internal::JsonArray>(seq_v->v)) {
                if (Status st = parse_normalizer(&child); !st) return st;
            }
            return Status::ok();
        }
        if (type == "Replace") {
            const JsonValue* pattern_v = get_member(*v, "pattern");
            if (!pattern_v || !pattern_v->is_object()) {
                return Status::error(StatusCode::VerifyFailed, "Replace normalizer missing pattern object");
            }
            std::string_view from;
            const JsonValue* str_v = pattern_v->get("String");
            if (!str_v || !as_string(str_v, from) || from.empty()) {
                return Status::error(StatusCode::Unsupported, "Replace normalizer only supports non-empty String patterns");
            }
            std::string_view to;
            if (!as_string(get_member(*v, "content"), to)) {
                return Status::error(StatusCode::VerifyFailed, "Replace normalizer missing content string");
            }
            normalizer_replacements.emplace_back(std::string(from), std::string(to));
            return Status::ok();
        }
        return Status::error(StatusCode::Unsupported, "unsupported normalizer type: " + std::string(type));
    }

    Status parse_split(const JsonValue& v) {
        const JsonValue* behavior_v = get_member(v, "behavior");
        std::string_view behavior = "Isolated";
        if (behavior_v) {
            if (!as_string(behavior_v, behavior)) {
                return Status::error(StatusCode::VerifyFailed, "Split pretokenizer behavior must be a string");
            }
        }
        DelimBehavior delim_beh = DelimBehavior::Isolated;
        if (behavior == "Isolated") delim_beh = DelimBehavior::Isolated;
        else if (behavior == "Removed") delim_beh = DelimBehavior::Removed;
        else if (behavior == "MergedWithPrevious") delim_beh = DelimBehavior::MergedPrevious;
        else if (behavior == "MergedWithNext") delim_beh = DelimBehavior::MergedNext;
        else if (behavior == "Contiguous") delim_beh = DelimBehavior::Contiguous;
        else {
            return Status::error(StatusCode::Unsupported,
                                 "Split pretokenizer behavior '" + std::string(behavior) + "' is not supported");
        }
        const bool invert = as_bool(get_member(v, "invert"), false);
        if (invert) {
            return Status::error(StatusCode::Unsupported, "Split pretokenizer with invert=true is not supported");
        }
        const JsonValue* pattern_v = get_member(v, "pattern");
        if (!pattern_v || !pattern_v->is_object()) {
            return Status::error(StatusCode::VerifyFailed, "Split pretokenizer missing pattern object");
        }
        if (const JsonValue* str_pat = pattern_v->get("String")) {
            std::string_view lit;
            if (!as_string(str_pat, lit) || lit.empty()) {
                return Status::error(StatusCode::Unsupported, "Split String pattern must be a non-empty string");
            }
            PreOp op;
            op.kind = PreOpKind::LiteralSplit;
            op.literal.assign(lit);
            op.delim = delim_beh;
            ops.push_back(std::move(op));
            return Status::ok();
        }
        const JsonValue* regex_v = pattern_v->get("Regex");
        if (!regex_v) {
            return Status::error(StatusCode::Unsupported, "only Regex and String Split patterns are supported");
        }
        std::string pattern;
        if (regex_v->is_string()) {
            pattern = std::get<std::string>(regex_v->v);
        } else if (regex_v->is_object()) {
            std::string_view pat;
            if (!as_string(regex_v->get("pattern"), pat)) {
                return Status::error(StatusCode::VerifyFailed, "Split Regex object missing pattern string");
            }
            const std::string_view syntax_v = [&]() -> std::string_view {
                std::string_view s;
                as_string(regex_v->get("syntax"), s);
                return s;
            }();
            if (!syntax_v.empty() && syntax_v != "oniguruma" && syntax_v != "rust") {
                return Status::error(StatusCode::Unsupported,
                                     "unsupported Split regex syntax: " + std::string(syntax_v));
            }
            pattern.assign(pat);
        } else {
            return Status::error(StatusCode::VerifyFailed, "Split Regex must be a string or object");
        }

        SplitKind kind;
        if (pattern == R"(\p{N}{1,3})") {
            kind = SplitKind::Digits1to3;
        } else if (pattern ==
                   R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)") {
            kind = SplitKind::Gpt2Regex;
        } else if (pattern ==
                   R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)") {
            kind = SplitKind::Llama3Regex;
        } else if (pattern ==
                   R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)") {
            kind = SplitKind::LlamaPlusRegex;
        } else if (pattern ==
                   R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)") {
            kind = SplitKind::Qwen2Regex;
        } else if (pattern ==
                   R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)") {
            kind = SplitKind::O200kRegex;
        } else if (pattern ==
                   R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)") {
            kind = SplitKind::Dory2Regex;
        } else {
            return Status::error(StatusCode::Unsupported,
                                 "unsupported Split regex pattern: " + json_snippet(pattern));
        }
        ops.push_back(PreOp{PreOpKind::Split, kind, std::string(), DelimBehavior::Isolated});
        return Status::ok();
    }

    Status parse_pre_tokenizer(const JsonValue& v) {
        if (v.is_null()) return Status::ok();
        if (!v.is_object()) {
            return Status::error(StatusCode::VerifyFailed, "pre_tokenizer must be an object or null");
        }
        std::string_view type;
        if (!as_string(get_member(v, "type"), type)) {
            return Status::error(StatusCode::VerifyFailed, "pre_tokenizer missing type");
        }
        if (type == "Sequence") {
            const JsonValue* seq_v = get_member(v, "pretokenizers");
            if (!seq_v || !seq_v->is_array()) {
                return Status::error(StatusCode::VerifyFailed, "pre_tokenizer Sequence missing pretokenizers array");
            }
            const auto& arr = std::get<io_internal::JsonArray>(seq_v->v);
            for (const JsonValue& child : arr) {
                if (Status st = parse_pre_tokenizer(child); !st) return st;
            }
            return Status::ok();
        }
        if (type == "Split") {
            return parse_split(v);
        }
        if (type == "ByteLevel") {
            return parse_byte_level(v, true);
        }
        return Status::error(StatusCode::Unsupported,
                             "unsupported pre_tokenizer type: " + std::string(type));
    }

    Status parse_decoder(const JsonValue* v) {
        if (!v || v->is_null()) return Status::ok();
        if (!v->is_object()) return Status::error(StatusCode::VerifyFailed, "decoder must be an object or null");
        std::string_view type;
        if (!as_string(get_member(*v, "type"), type)) {
            return Status::error(StatusCode::VerifyFailed, "decoder missing type");
        }
        if (type == "ByteLevel") {
            decode_byte_level = true;
            return Status::ok();
        }
        if (type == "Replace") {
            const JsonValue* pattern_v = get_member(*v, "pattern");
            if (!pattern_v || !pattern_v->is_object()) {
                return Status::error(StatusCode::VerifyFailed, "Replace decoder missing pattern object");
            }
            std::string_view from;
            const JsonValue* str_v = pattern_v->get("String");
            if (!str_v || !as_string(str_v, from) || from.empty()) {
                return Status::error(StatusCode::Unsupported, "Replace decoder only supports non-empty String patterns");
            }
            std::string_view to;
            if (!as_string(get_member(*v, "content"), to)) {
                return Status::error(StatusCode::VerifyFailed, "Replace decoder missing content string");
            }
            decoder_replacements.emplace_back(std::string(from), std::string(to));
            return Status::ok();
        }
        if (type == "ByteFallback") {
            decode_byte_fallback = true;
            return Status::ok();
        }
        if (type == "Fuse") {
            return Status::ok();
        }
        if (type == "Sequence") {
            const JsonValue* seq_v = get_member(*v, "decoders");
            if (!seq_v || !seq_v->is_array()) {
                return Status::error(StatusCode::VerifyFailed, "decoder Sequence missing decoders array");
            }
            for (const JsonValue& child : std::get<io_internal::JsonArray>(seq_v->v)) {
                if (Status st = parse_decoder(&child); !st) return st;
            }
            return Status::ok();
        }
        return Status::error(StatusCode::Unsupported, "unsupported decoder type: " + std::string(type));
    }

    void build_added_trie() {
        trie.clear();
        trie.emplace_back();
        for (size_t idx = 0; idx < added.size(); ++idx) {
            const std::string& content = added[idx].content;
            if (content.empty()) continue;
            int32_t node = 0;
            for (const char ch : content) {
                const uint8_t b = static_cast<uint8_t>(ch);
                int32_t next = -1;
                for (const auto& edge : trie[static_cast<size_t>(node)].next) {
                    if (edge.first == b) { next = edge.second; break; }
                }
                if (next < 0) {
                    next = static_cast<int32_t>(trie.size());
                    trie.emplace_back();
                    trie[static_cast<size_t>(node)].next.emplace_back(b, next);
                }
                node = next;
            }
            if (trie[static_cast<size_t>(node)].added_index < 0) {
                trie[static_cast<size_t>(node)].added_index = static_cast<int32_t>(idx);
            }
        }
    }

    static bool is_word_cp(uint32_t cp) { return is_letter(cp) || is_number(cp) || cp == '_'; }

    bool added_boundary_ok(std::string_view text, size_t start, size_t end) const {
        if (start > 0) {
            size_t p = start - 1;
            // Step back to a UTF-8 lead byte.
            while (p > 0 && (static_cast<unsigned char>(text[p]) & 0xC0) == 0x80) --p;
            const Utf8Char c = decode_utf8(text, p);
            if (is_word_cp(c.cp)) return false;
        }
        if (end < text.size()) {
            const Utf8Char c = decode_utf8(text, end);
            if (is_word_cp(c.cp)) return false;
        }
        return true;
    }

    // Returns index into `added` for the longest valid added-token match at pos, or -1.
    int32_t match_added(std::string_view text, size_t pos, size_t& end_out) const {
        if (trie.empty() || pos >= text.size()) return -1;
        int32_t node = 0;
        int32_t best = -1;
        size_t best_end = 0;
        for (size_t j = pos; j < text.size(); ++j) {
            const uint8_t b = static_cast<uint8_t>(text[j]);
            int32_t next = -1;
            for (const auto& edge : trie[static_cast<size_t>(node)].next) {
                if (edge.first == b) { next = edge.second; break; }
            }
            if (next < 0) break;
            node = next;
            const int32_t idx = trie[static_cast<size_t>(node)].added_index;
            if (idx >= 0) {
                const AddedToken& a = added[static_cast<size_t>(idx)];
                if (!a.single_word || added_boundary_ok(text, pos, j + 1)) {
                    best = idx;
                    best_end = j + 1;
                }
            }
        }
        if (best >= 0) end_out = best_end;
        return best;
    }

    Status encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
        if (piece.empty()) return Status::ok();
        {
            std::lock_guard<std::mutex> lock(cache_mu);
            const auto it = cache.find(piece);
            if (it != cache.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
                return Status::ok();
            }
        }

        std::vector<int32_t> res;
        if (ignore_merges) {
            const auto it = vocab.find(piece);
            if (it != vocab.end()) {
                res.push_back(it->second);
            }
        }
        if (res.empty()) {
            std::vector<std::string> syms;
            size_t pos = 0;
            while (pos < piece.size()) {
                const Utf8Char c = decode_utf8(piece, pos);
                syms.emplace_back(piece.substr(pos, c.len));
                pos += c.len;
            }
            while (syms.size() >= 2) {
                uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                std::string best_key;
                for (size_t k = 0; k + 1 < syms.size(); ++k) {
                    std::string key = syms[k];
                    key.push_back('\xFF');
                    key += syms[k + 1];
                    const auto it = merge_ranks.find(key);
                    if (it != merge_ranks.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_key = std::move(key);
                    }
                }
                if (best_rank == std::numeric_limits<uint32_t>::max()) break;
                std::vector<std::string> next;
                next.reserve(syms.size());
                size_t k = 0;
                while (k < syms.size()) {
                    if (k + 1 < syms.size()) {
                        std::string key = syms[k];
                        key.push_back('\xFF');
                        key += syms[k + 1];
                        if (key == best_key) {
                            next.push_back(syms[k] + syms[k + 1]);
                            k += 2;
                            continue;
                        }
                    }
                    next.push_back(std::move(syms[k]));
                    ++k;
                }
                syms.swap(next);
            }
            res.reserve(syms.size());
            for (const std::string& sym : syms) {
                const auto it = vocab.find(sym);
                if (it != vocab.end()) {
                    res.push_back(it->second);
                } else if (byte_fallback) {
                    bool ok = true;
                    for (const char ch : sym) {
                        const int32_t bid = byte_fallback_ids[static_cast<unsigned char>(ch)];
                        if (bid < 0) { ok = false; break; }
                    }
                    if (ok) {
                        for (const char ch : sym) {
                            res.push_back(byte_fallback_ids[static_cast<unsigned char>(ch)]);
                        }
                    } else if (unk_id >= 0) {
                        res.push_back(unk_id);
                    } else {
                        return Status::error(StatusCode::VerifyFailed,
                                             "BPE symbol not in vocab and no byte fallback/unk_token: " + sym);
                    }
                } else if (unk_id >= 0) {
                    res.push_back(unk_id);
                } else {
                    return Status::error(StatusCode::VerifyFailed,
                                         "BPE symbol not in vocab and no unk_token: " + sym);
                }
            }
        }

        out.insert(out.end(), res.begin(), res.end());
        if (piece.size() <= 1024u) {
            std::lock_guard<std::mutex> lock(cache_mu);
            cache.emplace(piece, std::move(res));
        }
        return Status::ok();
    }

    static std::string replace_all(std::string text, std::string_view from, std::string_view to) {
        if (from.empty()) return text;
        size_t pos = 0;
        while ((pos = text.find(from, pos)) != std::string::npos) {
            text.replace(pos, from.size(), to);
            pos += to.size();
        }
        return text;
    }

    Status encode_plain(std::string_view text, std::vector<int32_t>& ids) const {
        if (text.empty()) return Status::ok();
        std::string normalized;
        if (!normalizer_replacements.empty()) {
            normalized.assign(text);
            for (const auto& r : normalizer_replacements) {
                normalized = replace_all(std::move(normalized), r.first, r.second);
            }
            text = normalized;
        }
        std::vector<std::string> pieces;
        pieces.emplace_back(text);
        for (const PreOp& op : ops) {
            std::vector<std::string> next;
            for (const std::string& piece : pieces) {
                if (piece.empty()) continue;
                if (op.kind == PreOpKind::Split) {
                    std::vector<std::string> parts = split_piece(piece, op.split);
                    for (std::string& part : parts) {
                        if (!part.empty()) next.push_back(std::move(part));
                    }
                } else if (op.kind == PreOpKind::LiteralSplit) {
                    std::vector<std::string> parts = split_literal(piece, op.literal, op.delim);
                    for (std::string& part : parts) {
                        if (!part.empty()) next.push_back(std::move(part));
                    }
                } else { // ByteLevelMap
                    next.push_back(byte_level_encode(piece));
                }
            }
            pieces.swap(next);
        }
        for (const std::string& piece : pieces) {
            if (Status st = encode_piece(piece, ids); !st) return st;
        }
        return Status::ok();
    }
};

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

Status Tokenizer::from_json(std::string_view json, Tokenizer& out) {
    out.impl_ = std::make_unique<Impl>(); // reset any previous loaded state
    Impl& im = *out.impl_;
    im.model_type = "BPE";

    JsonValue root;
    {
        JsonParser parser(json, 64, 4'000'000);
        if (Status st = parser.parse(root); !st) return st;
    }
    if (!root.is_object()) {
        return Status::error(StatusCode::VerifyFailed, "tokenizer.json root must be an object");
    }

    // Normalizer (null, Replace, or sequence of Replace).
    if (Status st = im.parse_normalizer(get_member(root, "normalizer")); !st) return st;

    // Model (BPE).
    const JsonValue* model_v = get_member(root, "model");
    if (!model_v || !model_v->is_object()) {
        return Status::error(StatusCode::VerifyFailed, "tokenizer.json missing model object");
    }
    {
        std::string_view type;
        if (!as_string(get_member(*model_v, "type"), type)) {
            return Status::error(StatusCode::VerifyFailed, "tokenizer model missing type");
        }
        if (type != "BPE") {
            return Status::error(StatusCode::Unsupported,
                                 "unsupported tokenizer model type: " + std::string(type));
        }
        im.byte_fallback = as_bool(get_member(*model_v, "byte_fallback"), false);
        im.fuse_unk = as_bool(get_member(*model_v, "fuse_unk"), false);
        im.ignore_merges = as_bool(get_member(*model_v, "ignore_merges"), false);
    }

    const JsonValue* vocab_v = get_member(*model_v, "vocab");
    if (!vocab_v || !vocab_v->is_object()) {
        return Status::error(StatusCode::VerifyFailed, "tokenizer model missing vocab object");
    }
    {
        const auto& vocab_obj = std::get<JsonObject>(vocab_v->v);
        im.vocab.reserve(vocab_obj.size() * 2u + 1u);
        for (const auto& kv : vocab_obj) {
            int64_t id = -1;
            if (!as_i64(&kv.second, id) || id < 0 || id > std::numeric_limits<int32_t>::max()) {
                return Status::error(StatusCode::VerifyFailed, "invalid vocab id for token: " + kv.first);
            }
            const int32_t id32 = static_cast<int32_t>(id);
            im.ensure_id(id32);
            im.id_to_token[static_cast<size_t>(id32)] = kv.first;
            im.id_present[static_cast<size_t>(id32)] = 1;
            im.vocab.emplace(kv.first, id32);
        }
    }

    const JsonValue* merges_v = get_member(*model_v, "merges");
    if (merges_v && !merges_v->is_null()) {
        if (!merges_v->is_array()) {
            return Status::error(StatusCode::VerifyFailed, "tokenizer model merges must be an array");
        }
        const auto& merges = std::get<io_internal::JsonArray>(merges_v->v);
        uint32_t rank = 0;
        for (const JsonValue& entry : merges) {
            std::string a;
            std::string b;
            bool ok = false;
            if (entry.is_array()) {
                const auto& pair = std::get<io_internal::JsonArray>(entry.v);
                if (pair.size() == 2 && pair[0].is_string() && pair[1].is_string()) {
                    a = std::get<std::string>(pair[0].v);
                    b = std::get<std::string>(pair[1].v);
                    ok = true;
                }
            } else if (entry.is_string()) {
                const std::string& s = std::get<std::string>(entry.v);
                const size_t sp = s.find(' ');
                if (sp != std::string::npos) {
                    a = s.substr(0, sp);
                    b = s.substr(sp + 1);
                    ok = true;
                }
            }
            if (!ok) {
                return Status::error(StatusCode::VerifyFailed,
                                     "invalid BPE merge entry at rank " + std::to_string(rank));
            }
            std::string key;
            key.reserve(a.size() + 1 + b.size());
            key += a;
            key.push_back('\xFF');
            key += b;
            im.merge_ranks.emplace(std::move(key), rank);
            ++rank;
        }
    }

    // unk_token (resolved after added tokens are loaded).
    std::string unk_token;
    {
        std::string_view unk;
        if (as_string(get_member(*model_v, "unk_token"), unk)) unk_token.assign(unk);
    }

    // Added tokens.
    if (const JsonValue* added_v = get_member(root, "added_tokens"); added_v && !added_v->is_null()) {
        if (!added_v->is_array()) {
            return Status::error(StatusCode::VerifyFailed, "added_tokens must be an array");
        }
        const auto& arr = std::get<io_internal::JsonArray>(added_v->v);
        im.added.reserve(arr.size());
        for (const JsonValue& entry : arr) {
            if (!entry.is_object()) {
                return Status::error(StatusCode::VerifyFailed, "added_tokens entry must be an object");
            }
            int64_t id = -1;
            std::string_view content;
            if (!as_i64(get_member(entry, "id"), id) || id < 0 || id > std::numeric_limits<int32_t>::max()) {
                return Status::error(StatusCode::VerifyFailed, "added_tokens entry has invalid id");
            }
            if (!as_string(get_member(entry, "content"), content) || content.empty()) {
                return Status::error(StatusCode::VerifyFailed, "added_tokens entry missing content");
            }
            AddedToken a;
            a.id = static_cast<int32_t>(id);
            a.content.assign(content);
            a.special = as_bool(get_member(entry, "special"), false);
            a.lstrip = as_bool(get_member(entry, "lstrip"), false);
            a.rstrip = as_bool(get_member(entry, "rstrip"), false);
            a.single_word = as_bool(get_member(entry, "single_word"), false);
            im.ensure_id(a.id);
            im.id_to_token[static_cast<size_t>(a.id)] = a.content;
            im.id_present[static_cast<size_t>(a.id)] = 1;
            im.is_special[static_cast<size_t>(a.id)] = a.special ? 1 : 0;
            im.is_added[static_cast<size_t>(a.id)] = 1;
            im.added.push_back(std::move(a));
        }
        im.build_added_trie();
    }
    if (!unk_token.empty()) {
        im.unk_id = im.lookup_id(unk_token);
    }
    im.byte_fallback_ids.fill(-1);
    if (im.byte_fallback) {
        for (int b = 0; b < 256; ++b) {
            char name[8];
            std::snprintf(name, sizeof(name), "<0x%02X>", b);
            im.byte_fallback_ids[static_cast<size_t>(b)] = im.lookup_id(name);
        }
    }

    // Pre-tokenizer.
    if (const JsonValue* pt_v = get_member(root, "pre_tokenizer"); pt_v && !pt_v->is_null()) {
        if (Status st = im.parse_pre_tokenizer(*pt_v); !st) return st;
    }

    // Decoder.
    if (Status st = im.parse_decoder(get_member(root, "decoder")); !st) return st;

    // Post-processor.
    if (const JsonValue* pp_v = get_member(root, "post_processor"); pp_v && !pp_v->is_null()) {
        if (!pp_v->is_object()) {
            return Status::error(StatusCode::VerifyFailed, "post_processor must be an object or null");
        }
        std::string_view type;
        if (!as_string(get_member(*pp_v, "type"), type)) {
            return Status::error(StatusCode::VerifyFailed, "post_processor missing type");
        }
        if (type == "TemplateProcessing") {
            const JsonValue* single_v = get_member(*pp_v, "single");
            if (!single_v || !single_v->is_array()) {
                return Status::error(StatusCode::VerifyFailed, "TemplateProcessing missing single array");
            }
            bool seen_sequence = false;
            for (const JsonValue& item : std::get<io_internal::JsonArray>(single_v->v)) {
                if (!item.is_object()) {
                    return Status::error(StatusCode::VerifyFailed, "bad TemplateProcessing single item");
                }
                if (const JsonValue* seq_v = item.get("Sequence")) {
                    if (seen_sequence) {
                        return Status::error(StatusCode::Unsupported,
                                             "TemplateProcessing with multiple Sequence items is not supported");
                    }
                    if (seq_v->is_object()) {
                        std::string_view seq_id = "A";
                        if (const JsonValue* idv = seq_v->get("id"); idv) {
                            if (!as_string(idv, seq_id)) {
                                return Status::error(StatusCode::VerifyFailed, "bad Sequence id in template");
                            }
                        }
                        if (seq_id != "A") {
                            return Status::error(StatusCode::Unsupported, "TemplateProcessing only supports sequence A");
                        }
                    }
                    seen_sequence = true;
                    continue;
                }
                if (const JsonValue* sp_v = item.get("SpecialToken")) {
                    std::vector<int32_t> sp_ids;
                    if (!sp_v->is_object()) {
                        return Status::error(StatusCode::VerifyFailed, "bad SpecialToken entry in template");
                    }
                    if (const JsonValue* ids_v = sp_v->get("ids"); ids_v && ids_v->is_array()) {
                        for (const JsonValue& idv : std::get<io_internal::JsonArray>(ids_v->v)) {
                            int64_t id = -1;
                            if (!as_i64(&idv, id)) {
                                return Status::error(StatusCode::VerifyFailed, "bad SpecialToken id");
                            }
                            sp_ids.push_back(static_cast<int32_t>(id));
                        }
                    } else {
                        std::string_view tok;
                        if (!as_string(sp_v->get("id"), tok)) {
                            return Status::error(StatusCode::VerifyFailed, "SpecialToken missing id");
                        }
                        const int32_t id = im.lookup_id(tok);
                        if (id < 0) {
                            return Status::error(StatusCode::VerifyFailed,
                                                 "SpecialToken not found: " + std::string(tok));
                        }
                        sp_ids.push_back(id);
                    }
                    auto& dest = seen_sequence ? im.template_suffix : im.template_prefix;
                    dest.insert(dest.end(), sp_ids.begin(), sp_ids.end());
                    continue;
                }
                return Status::error(StatusCode::Unsupported,
                                     "unsupported TemplateProcessing single item");
            }
            im.template_has_sequence = seen_sequence;
        } else if (type == "ByteLevel") {
            // no special tokens
        } else {
            return Status::error(StatusCode::Unsupported,
                                 "unsupported post_processor type: " + std::string(type));
        }
    }

    return Status::ok();
}

Status Tokenizer::load_file(const std::string& path, Tokenizer& out) {
    std::string text;
    if (!io_internal::read_file_text(path, text, 256ull * 1024ull * 1024ull)) {
        return Status::error(StatusCode::NotFound, "failed to read tokenizer file: " + path);
    }
    return from_json(text, out);
}

// ---------------------------------------------------------------------------
// Public methods
// ---------------------------------------------------------------------------

Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Status Tokenizer::encode(std::string_view text, std::vector<int32_t>& ids, bool add_special_tokens) const {
    ids.clear();
    if (!impl_) return Status::error(StatusCode::InvalidArg, "tokenizer not loaded");
    const Impl& im = *impl_;

    if (add_special_tokens) {
        ids.insert(ids.end(), im.template_prefix.begin(), im.template_prefix.end());
    }

    std::string owned;
    std::string_view s = text;
    if (im.add_prefix_space && !s.empty() && s[0] != ' ') {
        owned.reserve(s.size() + 1);
        owned.push_back(' ');
        owned.append(s);
        s = owned;
    }

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < s.size()) {
        size_t match_end = 0;
        const int32_t aidx = im.match_added(s, pos, match_end);
        if (aidx >= 0) {
            const AddedToken& a = im.added[static_cast<size_t>(aidx)];
            size_t plain_end = pos;
            if (a.lstrip) {
                while (plain_end > seg_start && std::isspace(static_cast<unsigned char>(s[plain_end - 1]))) {
                    --plain_end;
                }
            }
            if (plain_end > seg_start) {
                if (Status st = im.encode_plain(s.substr(seg_start, plain_end - seg_start), ids); !st) return st;
            }
            ids.push_back(a.id);
            pos = match_end;
            if (a.rstrip) {
                while (pos < s.size()) {
                    const Utf8Char c = decode_utf8(s, pos);
                    if (!is_ws(c.cp)) break;
                    pos += c.len;
                }
            }
            seg_start = pos;
        } else {
            pos += decode_utf8(s, pos).len;
        }
    }
    if (seg_start < s.size()) {
        if (Status st = im.encode_plain(s.substr(seg_start), ids); !st) return st;
    }

    if (im.fuse_unk && im.unk_id >= 0) {
        std::vector<int32_t> fused;
        fused.reserve(ids.size());
        for (int32_t id : ids) {
            if (id == im.unk_id && !fused.empty() && fused.back() == im.unk_id) continue;
            fused.push_back(id);
        }
        ids.swap(fused);
    }

    if (add_special_tokens) {
        ids.insert(ids.end(), im.template_suffix.begin(), im.template_suffix.end());
    }
    return Status::ok();
}

Status Tokenizer::decode(const int32_t* ids, size_t count, std::string& text,
                         bool skip_special_tokens) const {
    if (!impl_) return Status::error(StatusCode::InvalidArg, "tokenizer not loaded");
    if (count > 0 && !ids) return Status::error(StatusCode::InvalidArg, "decode ids pointer is null");
    const Impl& im = *impl_;
    std::string out;
    std::string pending_bytes;
    auto flush_pending = [&]() {
        if (!pending_bytes.empty()) {
            out += pending_bytes;
            pending_bytes.clear();
        }
    };
    for (size_t i = 0; i < count; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || static_cast<size_t>(id) >= im.size() || !im.id_present[static_cast<size_t>(id)]) {
            continue; // HuggingFace decoders ignore unknown ids
        }
        if (skip_special_tokens && im.is_special[static_cast<size_t>(id)]) continue;
        const std::string& tok = im.id_to_token[static_cast<size_t>(id)];
        if (im.decode_byte_fallback && !im.is_added[static_cast<size_t>(id)] &&
            tok.size() == 6 && tok.compare(0, 3, "<0x") == 0 && tok[5] == '>') {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return -1;
            };
            const int hi = hex(tok[3]);
            const int lo = hex(tok[4]);
            if (hi >= 0 && lo >= 0) {
                pending_bytes.push_back(static_cast<char>((hi << 4) | lo));
                continue;
            }
        }
        flush_pending();
        std::string piece;
        if (im.decode_byte_level && !im.is_added[static_cast<size_t>(id)]) {
            piece = byte_level_decode_token(tok);
        } else {
            piece = tok;
        }
        for (const auto& r : im.decoder_replacements) {
            piece = Impl::replace_all(std::move(piece), r.first, r.second);
        }
        out += piece;
    }
    flush_pending();
    text = std::move(out);
    return Status::ok();
}

size_t Tokenizer::vocab_size() const { return impl_ ? impl_->size() : 0u; }

const std::string* Tokenizer::id_to_token(int32_t id) const {
    if (!impl_ || id < 0 || static_cast<size_t>(id) >= impl_->size() ||
        !impl_->id_present[static_cast<size_t>(id)]) {
        return nullptr;
    }
    return &impl_->id_to_token[static_cast<size_t>(id)];
}

int32_t Tokenizer::token_to_id(std::string_view token, int32_t fallback) const {
    if (!impl_) return fallback;
    const int32_t id = impl_->lookup_id(token);
    return id >= 0 ? id : fallback;
}

bool Tokenizer::is_special(int32_t id) const {
    return impl_ && id >= 0 && static_cast<size_t>(id) < impl_->size() &&
           impl_->is_special[static_cast<size_t>(id)] != 0;
}

bool Tokenizer::is_added(int32_t id) const {
    return impl_ && id >= 0 && static_cast<size_t>(id) < impl_->size() &&
           impl_->is_added[static_cast<size_t>(id)] != 0;
}

std::string_view Tokenizer::model_type() const {
    return impl_ ? std::string_view(impl_->model_type) : std::string_view();
}

void Tokenizer::clear_cache() const {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->cache_mu);
    impl_->cache.clear();
}

} // namespace loom
