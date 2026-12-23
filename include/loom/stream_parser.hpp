#pragma once

#include "loom/tokenizer.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace loom {

// Incremental UTF-8 decoder for byte-level BPE token streams.
// Buffers decoded bytes across token boundaries so multi-byte UTF-8 characters
// are never emitted half-formed in streaming SSE deltas.
class Utf8StreamDecoder {
public:
    explicit Utf8StreamDecoder(const Tokenizer& tokenizer, bool skip_special_tokens = true);

    void reset();

    // Appends one token id and returns any newly complete valid UTF-8 prefix.
    std::string push(int32_t token_id);

    // Flushes any remaining buffered bytes (replacing truncated trailing bytes
    // with U+FFFD if the stream ended mid-character).
    std::string flush();

private:
    const Tokenizer& tokenizer_;
    bool skip_special_ = true;
    std::vector<int32_t> all_ids_;
    std::string emitted_;
    std::string pending_;
};

// Multi-string stop-sequence hold-back filter for streaming text output.
// Holds back at most (max_stop_len - 1) trailing bytes so a partial stop
// string never leaks into emitted deltas before the full sequence arrives.
class StopSequenceFilter {
public:
    explicit StopSequenceFilter(std::vector<std::string> stop_sequences = {});

    void reset();

    // Feeds text delta; appends safe-to-emit text to `emit_out`.
    // Returns true if a stop sequence matched (`matched_stop()` returns it).
    bool push(std::string_view chunk, std::string& emit_out);

    // Emits any remaining held-back tail when generation ends without a stop match.
    void flush(std::string& emit_out);

    bool matched() const { return matched_; }
    const std::string& matched_stop() const { return matched_stop_; }

private:
    std::vector<std::string> stops_;
    size_t max_stop_len_ = 0;
    std::string pending_;
    bool matched_ = false;
    std::string matched_stop_;
};

enum class StreamChannel : uint8_t {
    Text = 0,
    Reasoning = 1,
};

struct StreamChunk {
    StreamChannel channel = StreamChannel::Text;
    std::string text;
};

// Incremental splitter for inline reasoning tags (e.g., <think>...</think>).
// Holds back partial tag prefixes across chunk boundaries so neither "<think"
// nor "</thin" leaks into emitted user text.
class ThinkStreamSplitter {
public:
    ThinkStreamSplitter(std::string open_tag = "<think>", std::string close_tag = "</think>");

    void reset();

    // Feeds newly emitted text and appends typed Reasoning/Text chunks to `out`.
    void push(std::string_view chunk, std::vector<StreamChunk>& out);

    // Flushes any trailing buffered text at end of stream.
    void flush(std::vector<StreamChunk>& out);

    bool in_reasoning() const { return in_reasoning_; }

private:
    std::string open_tag_;
    std::string close_tag_;
    std::string pending_;
    bool in_reasoning_ = false;
};

} // namespace loom
