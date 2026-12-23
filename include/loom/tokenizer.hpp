#pragma once

#include "loom/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace loom {

// Pure-C++ HuggingFace tokenizer.json loader for byte-level BPE tokenizers
// (MiniCPM5, GPT-2, Llama 3, Qwen2/3 style pre-tokenizers).
//
// Supported tokenizer.json pieces:
//   - model: BPE with `vocab` + `merges` (pair arrays or "a b" strings)
//   - pre_tokenizer: Sequence of Split(regex) stages + ByteLevel (and
//     standalone ByteLevel with its built-in GPT-2 regex)
//   - added_tokens (matched before pre-tokenization, longest match wins)
//   - post_processor: TemplateProcessing (single sequence)
//   - decoder: ByteLevel
//
// Unsupported components (normalizers, WordPiece/Unigram models, padding /
// truncation) are rejected at load time with StatusCode::Unsupported rather
// than silently producing different ids.
class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    static Status load_file(const std::string& path, Tokenizer& out);
    static Status from_json(std::string_view json, Tokenizer& out);

    // Encodes UTF-8 text into token ids. When add_special_tokens is true the
    // tokenizer's post-processor template is applied (e.g. a leading BOS).
    Status encode(std::string_view text, std::vector<int32_t>& ids,
                  bool add_special_tokens = true) const;

    // Decodes ids back to UTF-8 text. With skip_special_tokens true, tokens
    // flagged `special` in added_tokens are omitted.
    Status decode(const int32_t* ids, size_t count, std::string& text,
                  bool skip_special_tokens = false) const;
    Status decode(const std::vector<int32_t>& ids, std::string& text,
                  bool skip_special_tokens = false) const {
        return decode(ids.data(), ids.size(), text, skip_special_tokens);
    }

    // Metadata.
    size_t vocab_size() const;
    const std::string* id_to_token(int32_t id) const;
    int32_t token_to_id(std::string_view token, int32_t fallback = -1) const;
    bool is_special(int32_t id) const;
    bool is_added(int32_t id) const;
    std::string_view model_type() const;

    // Drops the pre-token BPE cache (results are deterministic either way).
    void clear_cache() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace loom
