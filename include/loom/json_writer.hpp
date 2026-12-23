#pragma once

#include <cstdio>
#include <string>
#include <string_view>

namespace loom {

inline std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

inline std::string json_error_body(std::string_view message,
                                   std::string_view type = "invalid_request_error",
                                   std::string_view code = "",
                                   std::string_view param = "") {
    std::string s = "{\"error\":{\"message\":";
    s.append(json_quote(message));
    s.append(",\"type\":");
    s.append(json_quote(type));
    s.append(",\"param\":");
    s.append(param.empty() ? "null" : json_quote(param));
    s.append(",\"code\":");
    s.append(code.empty() ? "null" : json_quote(code));
    s.append("}}");
    return s;
}

} // namespace loom
