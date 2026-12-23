#include "loom/stream_parser.hpp"

#include <algorithm>

namespace loom {

namespace {

// Returns the byte length of the longest valid UTF-8 prefix of `s`.
// Incomplete multi-byte trailing sequences are left out so the caller holds
// them until the next token arrives; invalid lead/continuation bytes advance
// cleanly so streaming never deadlocks on malformed bytes.
size_t valid_utf8_prefix_len(std::string_view s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        size_t need = 0;
        if ((b0 & 0xE0u) == 0xC0u) need = 2;
        else if ((b0 & 0xF0u) == 0xE0u) need = 3;
        else if ((b0 & 0xF8u) == 0xF0u) need = 4;
        else {
            // Stray continuation or invalid lead byte: emit as-is to avoid stalling.
            ++i;
            continue;
        }
        if (i + need > n) {
            // Check whether available continuation bytes are valid so far.
            bool ok = true;
            for (size_t k = 1; i + k < n; ++k) {
                const unsigned char bk = static_cast<unsigned char>(s[i + k]);
                if ((bk & 0xC0u) != 0x80u) {
                    ok = false;
                    break;
                }
            }
            if (ok) return i; // Hold back incomplete multi-byte character.
            ++i;
            continue;
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            const unsigned char bk = static_cast<unsigned char>(s[i + k]);
            if ((bk & 0xC0u) != 0x80u) {
                ok = false;
                break;
            }
        }
        i += ok ? need : 1;
    }
    return n;
}

size_t longest_partial_prefix_match(std::string_view buf, std::string_view needle) {
    const size_t max_k = std::min(buf.size(), needle.size() > 0 ? needle.size() - 1 : 0);
    for (size_t k = max_k; k > 0; --k) {
        if (buf.compare(buf.size() - k, k, needle, 0, k) == 0) {
            return k;
        }
    }
    return 0;
}

void append_chunk(std::vector<StreamChunk>& out, StreamChannel ch, std::string_view text) {
    if (text.empty()) return;
    if (!out.empty() && out.back().channel == ch) {
        out.back().text.append(text);
    } else {
        out.push_back(StreamChunk{ch, std::string(text)});
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Utf8StreamDecoder
// ---------------------------------------------------------------------------
Utf8StreamDecoder::Utf8StreamDecoder(const Tokenizer& tokenizer, bool skip_special_tokens)
    : tokenizer_(tokenizer), skip_special_(skip_special_tokens) {}

void Utf8StreamDecoder::reset() {
    all_ids_.clear();
    emitted_.clear();
    pending_.clear();
}

std::string Utf8StreamDecoder::push(int32_t token_id) {
    all_ids_.push_back(token_id);
    std::string full;
    if (!tokenizer_.decode(all_ids_, full, skip_special_)) {
        return {};
    }
    if (full.size() <= emitted_.size() + pending_.size()) {
        // Re-decoded output did not grow (e.g., skipped special token or normalization).
        return {};
    }
    const std::string_view newly_added(full.data() + emitted_.size(), full.size() - emitted_.size());
    const size_t safe_len = valid_utf8_prefix_len(newly_added);
    std::string out(newly_added.substr(0, safe_len));
    emitted_.append(out);
    pending_.assign(newly_added.substr(safe_len));
    return out;
}

std::string Utf8StreamDecoder::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    emitted_.append(out);
    return out;
}

// ---------------------------------------------------------------------------
// StopSequenceFilter
// ---------------------------------------------------------------------------
StopSequenceFilter::StopSequenceFilter(std::vector<std::string> stop_sequences) {
    for (std::string& s : stop_sequences) {
        if (!s.empty()) {
            max_stop_len_ = std::max(max_stop_len_, s.size());
            stops_.push_back(std::move(s));
        }
    }
}

void StopSequenceFilter::reset() {
    pending_.clear();
    matched_ = false;
    matched_stop_.clear();
}

bool StopSequenceFilter::push(std::string_view chunk, std::string& emit_out) {
    if (matched_ || chunk.empty()) return matched_;
    pending_.append(chunk);
    if (stops_.empty()) {
        emit_out.append(pending_);
        pending_.clear();
        return false;
    }

    // Find the earliest complete stop match inside pending_.
    size_t best_pos = std::string::npos;
    size_t best_idx = 0;
    for (size_t i = 0; i < stops_.size(); ++i) {
        const size_t pos = pending_.find(stops_[i]);
        if (pos != std::string::npos &&
            (pos < best_pos || (pos == best_pos && stops_[i].size() > stops_[best_idx].size()))) {
            best_pos = pos;
            best_idx = i;
        }
    }
    if (best_pos != std::string::npos) {
        emit_out.append(pending_, 0, best_pos);
        pending_.clear();
        matched_ = true;
        matched_stop_ = stops_[best_idx];
        return true;
    }

    // Hold back only the longest suffix that matches a proper prefix of any stop sequence.
    size_t hold = 0;
    for (const std::string& s : stops_) {
        hold = std::max(hold, longest_partial_prefix_match(pending_, s));
    }
    if (pending_.size() > hold) {
        const size_t emit_len = pending_.size() - hold;
        emit_out.append(pending_, 0, emit_len);
        pending_.erase(0, emit_len);
    }
    return false;
}

void StopSequenceFilter::flush(std::string& emit_out) {
    if (!matched_ && !pending_.empty()) {
        emit_out.append(pending_);
        pending_.clear();
    }
}

// ---------------------------------------------------------------------------
// ThinkStreamSplitter
// ---------------------------------------------------------------------------
ThinkStreamSplitter::ThinkStreamSplitter(std::string open_tag, std::string close_tag)
    : open_tag_(std::move(open_tag)), close_tag_(std::move(close_tag)) {}

void ThinkStreamSplitter::reset() {
    pending_.clear();
    in_reasoning_ = false;
}

void ThinkStreamSplitter::push(std::string_view chunk, std::vector<StreamChunk>& out) {
    if (chunk.empty()) return;
    pending_.append(chunk);
    while (!pending_.empty()) {
        const std::string& tag = in_reasoning_ ? close_tag_ : open_tag_;
        const StreamChannel ch = in_reasoning_ ? StreamChannel::Reasoning : StreamChannel::Text;
        if (tag.empty()) {
            append_chunk(out, ch, pending_);
            pending_.clear();
            return;
        }
        const size_t pos = pending_.find(tag);
        if (pos != std::string::npos) {
            append_chunk(out, ch, std::string_view(pending_).substr(0, pos));
            pending_.erase(0, pos + tag.size());
            in_reasoning_ = !in_reasoning_;
            continue;
        }
        const size_t hold = longest_partial_prefix_match(pending_, tag);
        if (pending_.size() > hold) {
            const size_t emit_len = pending_.size() - hold;
            append_chunk(out, ch, std::string_view(pending_).substr(0, emit_len));
            pending_.erase(0, emit_len);
        }
        return;
    }
}

void ThinkStreamSplitter::flush(std::vector<StreamChunk>& out) {
    if (!pending_.empty()) {
        append_chunk(out, in_reasoning_ ? StreamChannel::Reasoning : StreamChannel::Text, pending_);
        pending_.clear();
    }
}

} // namespace loom
