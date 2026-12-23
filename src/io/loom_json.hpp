#pragma once

#include "loom/types.hpp"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace loom::io_internal {

constexpr uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;
constexpr size_t kMaxJsonDepth = 16u;
constexpr size_t kMaxJsonObjects = 65536u;

struct JsonValue;
using JsonObject = std::unordered_map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> v;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_number() const { return std::holds_alternative<double>(v); }
    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<JsonArray>(v); }
    bool is_object() const { return std::holds_alternative<JsonObject>(v); }

    const JsonValue* get(std::string_view key) const {
        if (!is_object()) return nullptr;
        const auto& obj = std::get<JsonObject>(v);
        auto it = obj.find(std::string(key));
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view text, size_t max_depth = kMaxJsonDepth, size_t max_objs = kMaxJsonObjects)
        : s_(text), max_depth_(max_depth), max_objs_(max_objs) {}

    Status parse(JsonValue& out) {
        skip_ws();
        if (Status st = parse_value(out, 0); !st) return st;
        skip_ws();
        if (pos_ != s_.size()) {
            return Status::error(StatusCode::VerifyFailed, "JSON trailing garbage");
        }
        return Status::ok();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool consume(char c) {
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    Status parse_string(std::string& out) {
        if (!consume('"')) return Status::error(StatusCode::VerifyFailed, "JSON expected '\"'");
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return Status::ok();
            if (static_cast<unsigned char>(c) < 0x20) {
                return Status::error(StatusCode::VerifyFailed, "JSON control char in string");
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) return Status::error(StatusCode::VerifyFailed, "JSON truncated escape");
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return Status::error(StatusCode::VerifyFailed, "JSON short \\u");
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else return Status::error(StatusCode::VerifyFailed, "JSON invalid \\u hex");
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            uint32_t low = 0;
                            for (int j = 0; j < 4; ++j) {
                                const char h = s_[pos_ + 2 + static_cast<size_t>(j)];
                                low <<= 4;
                                if (h >= '0' && h <= '9') low |= static_cast<uint32_t>(h - '0');
                                else if (h >= 'a' && h <= 'f') low |= static_cast<uint32_t>(10 + h - 'a');
                                else if (h >= 'A' && h <= 'F') low |= static_cast<uint32_t>(10 + h - 'A');
                                else return Status::error(StatusCode::VerifyFailed, "JSON invalid \\u hex");
                            }
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
                                pos_ += 6;
                            }
                        }
                        if (cp >= 0xD800 && cp <= 0xDFFF) {
                            return Status::error(StatusCode::VerifyFailed, "JSON unpaired surrogate");
                        }
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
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
                        break;
                    }
                    default:
                        return Status::error(StatusCode::VerifyFailed, "JSON bad escape");
                }
            } else {
                out.push_back(c);
            }
            if (out.size() > (16u * 1024u * 1024u)) {
                return Status::error(StatusCode::VerifyFailed, "JSON string exceeds cap");
            }
        }
        return Status::error(StatusCode::VerifyFailed, "JSON unterminated string");
    }

    Status parse_number(double& out) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return Status::error(StatusCode::VerifyFailed, "JSON bad number");
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ == start) return Status::error(StatusCode::VerifyFailed, "JSON invalid number");
        try {
            out = std::stod(std::string(s_.substr(start, pos_ - start)));
        } catch (...) {
            return Status::error(StatusCode::VerifyFailed, "JSON number parse failed");
        }
        return Status::ok();
    }

    Status parse_array(JsonValue& out, size_t depth) {
        if (!consume('[')) return Status::error(StatusCode::VerifyFailed, "JSON expected '['");
        JsonArray arr;
        skip_ws();
        if (consume(']')) {
            out.v = std::move(arr);
            return Status::ok();
        }
        while (true) {
            skip_ws();
            JsonValue elem;
            if (Status st = parse_value(elem, depth + 1); !st) return st;
            arr.push_back(std::move(elem));
            if (arr.size() > max_objs_ * 4u) {
                return Status::error(StatusCode::VerifyFailed, "JSON array exceeds cap");
            }
            skip_ws();
            if (consume(']')) break;
            if (!consume(',')) return Status::error(StatusCode::VerifyFailed, "JSON expected ',' or ']'");
        }
        out.v = std::move(arr);
        return Status::ok();
    }

    Status parse_object(JsonValue& out, size_t depth) {
        if (!consume('{')) return Status::error(StatusCode::VerifyFailed, "JSON expected '{'");
        JsonObject obj;
        skip_ws();
        if (consume('}')) {
            out.v = std::move(obj);
            return Status::ok();
        }
        while (true) {
            skip_ws();
            std::string key;
            if (Status st = parse_string(key); !st) return st;
            skip_ws();
            if (!consume(':')) return Status::error(StatusCode::VerifyFailed, "JSON expected ':'");
            skip_ws();
            JsonValue val;
            if (Status st = parse_value(val, depth + 1); !st) return st;
            obj.insert_or_assign(std::move(key), std::move(val));
            if (obj.size() > max_objs_ + 16u) {
                return Status::error(StatusCode::VerifyFailed, "JSON object exceeds cap");
            }
            skip_ws();
            if (consume('}')) break;
            if (!consume(',')) return Status::error(StatusCode::VerifyFailed, "JSON expected ',' or '}'");
        }
        out.v = std::move(obj);
        return Status::ok();
    }

    Status parse_value(JsonValue& out, size_t depth) {
        if (depth > max_depth_) {
            return Status::error(StatusCode::VerifyFailed, "JSON nesting exceeds cap");
        }
        if (pos_ >= s_.size()) return Status::error(StatusCode::VerifyFailed, "JSON unexpected EOF");
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth);
        if (c == '[') return parse_array(out, depth);
        if (c == '"') {
            std::string str;
            if (Status st = parse_string(str); !st) return st;
            out.v = std::move(str);
            return Status::ok();
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") { pos_ += 4; out.v = true; return Status::ok(); }
        if (c == 'f' && s_.substr(pos_, 5) == "false") { pos_ += 5; out.v = false; return Status::ok(); }
        if (c == 'n' && s_.substr(pos_, 4) == "null") { pos_ += 4; out.v = nullptr; return Status::ok(); }
        double num = 0.0;
        if (Status st = parse_number(num); !st) return st;
        out.v = num;
        return Status::ok();
    }

    std::string_view s_;
    size_t pos_ = 0;
    size_t max_depth_ = kMaxJsonDepth;
    size_t max_objs_ = kMaxJsonObjects;
};

inline bool read_file_text(const std::string& path, std::string& out, uint64_t max_bytes = kMaxHeaderBytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz < 0 || static_cast<uint64_t>(sz) > max_bytes) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(out.data(), sz));
}

inline bool safe_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool get_u32(const JsonObject& obj, std::string_view k, uint32_t& out) {
    auto it = obj.find(std::string(k));
    if (it == obj.end() || !it->second.is_number()) return false;
    const double d = std::get<double>(it->second.v);
    if (d < 0.0 || d > static_cast<double>(UINT32_MAX)) return false;
    out = static_cast<uint32_t>(d);
    return true;
}

} // namespace loom::io_internal
