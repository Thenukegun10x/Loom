#include "loom/chat_template.hpp"
#include "loom/json_writer.hpp"
#include "io/loom_json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <unordered_map>

namespace loom {

namespace {

using loom::io_internal::JsonArray;
using loom::io_internal::JsonObject;
using loom::io_internal::JsonParser;
using loom::io_internal::JsonValue;

std::atomic<uint64_t> g_call_seq{1};

constexpr uint32_t kTyString  = 1u << 0;
constexpr uint32_t kTyInteger = 1u << 1;
constexpr uint32_t kTyNumber  = 1u << 2;
constexpr uint32_t kTyBoolean = 1u << 3;
constexpr uint32_t kTyArray   = 1u << 4;
constexpr uint32_t kTyObject  = 1u << 5;
constexpr uint32_t kTyNull    = 1u << 6;

using ParamSchemaMap = std::unordered_map<std::string, uint32_t>;
using ToolSchemaMap = std::unordered_map<std::string, ParamSchemaMap>;

bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == ':';
}

std::string_view trim_ws(std::string_view s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && is_ascii_ws(s[a])) ++a;
    while (b > a && is_ascii_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::string lstrip_newlines(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && s[i] == '\n') ++i;
    return std::string(s.substr(i));
}

std::string strip_newlines(std::string_view s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && s[a] == '\n') ++a;
    while (b > a && s[b - 1] == '\n') --b;
    return std::string(s.substr(a, b - a));
}

std::string format_tool_definitions(const std::vector<std::string>& tools_json) {
    std::string out =
        "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    for (const std::string& tj : tools_json) {
        out.push_back('\n');
        out.append(tj);
    }
    out.append(
        "\n</tools>\n\nTool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
        "- When calling a function, return an XML object within <function ... </function> using:\n"
        "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
        "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>");
    return out;
}

void append_cdata_escaped(std::string& out, std::string_view v) {
    out.append("<![CDATA[");
    size_t pos = 0;
    while (pos < v.size()) {
        const size_t hit = v.find("]]>", pos);
        if (hit == std::string_view::npos) {
            out.append(v.substr(pos));
            break;
        }
        out.append(v.substr(pos, hit - pos));
        out.append("]]]]><![CDATA[>");
        pos = hit + 3;
    }
    out.append("]]>");
}

std::string format_tool_call_xml(const ToolCallItem& tc) {
    std::string out = "<function name=\"";
    out.append(tc.name);
    out.append("\">");
    for (const auto& [k, v] : tc.params) {
        out.append("<param name=\"");
        out.append(k);
        out.append("\">");
        const bool need_cdata = (v.find('<') != std::string::npos) ||
                                (v.find('&') != std::string::npos) ||
                                (v.find('\n') != std::string::npos);
        if (need_cdata) {
            append_cdata_escaped(out, v);
        } else {
            out.append(v);
        }
        out.append("</param>");
    }
    out.append("</function>");
    return out;
}

std::string normalize_role(std::string_view r) {
    if (r == "developer") return "system";
    return std::string(r);
}

std::string xml_unescape_basic(std::string_view s) {
    if (s.find('&') == std::string_view::npos) return std::string(s);
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '&') {
            if (s.compare(i, 4, "&lt;") == 0) { out.push_back('<'); i += 4; continue; }
            if (s.compare(i, 4, "&gt;") == 0) { out.push_back('>'); i += 4; continue; }
            if (s.compare(i, 5, "&amp;") == 0) { out.push_back('&'); i += 5; continue; }
            if (s.compare(i, 6, "&quot;") == 0) { out.push_back('"'); i += 6; continue; }
            if (s.compare(i, 6, "&apos;") == 0) { out.push_back('\''); i += 6; continue; }
        }
        out.push_back(s[i++]);
    }
    return out;
}

bool starts_with_tag_open(std::string_view text, size_t pos, std::string_view tag_name) {
    if (pos + 1 + tag_name.size() > text.size()) return false;
    if (text[pos] != '<') return false;
    if (text.compare(pos + 1, tag_name.size(), tag_name) != 0) return false;
    const size_t after = pos + 1 + tag_name.size();
    if (after >= text.size()) return false;
    const char c = text[after];
    return is_ascii_ws(c) || c == '/' || c == '>';
}

// Finds the closing '>' of an XML opening tag, skipping single/double quoted attribute values.
// Sets `self_closing` when terminated by "/>".
size_t find_tag_end(std::string_view text, size_t from, bool& self_closing) {
    self_closing = false;
    char quote = '\0';
    for (size_t i = from; i < text.size(); ++i) {
        const char c = text[i];
        if (quote != '\0') {
            if (c == quote) quote = '\0';
            continue;
        }
        if (c == '"' || c == '\'') {
            quote = c;
            continue;
        }
        if (c == '>') {
            size_t j = i;
            while (j > from && is_ascii_ws(text[j - 1])) --j;
            self_closing = (j > from && text[j - 1] == '/');
            return i;
        }
    }
    return std::string_view::npos;
}

// Finds `close_tag` starting at `from`, skipping <![CDATA[...]]> regions so literal
// closing tags inside CDATA payloads do not truncate the surrounding element.
size_t find_close_tag_cdata_aware(std::string_view text, size_t from, std::string_view close_tag) {
    constexpr std::string_view kCdataStart = "<![CDATA[";
    constexpr std::string_view kCdataEnd = "]]>";
    size_t i = from;
    while (i < text.size()) {
        if (text.compare(i, kCdataStart.size(), kCdataStart) == 0) {
            const size_t ce = text.find(kCdataEnd, i + kCdataStart.size());
            if (ce == std::string_view::npos) return std::string_view::npos;
            i = ce + kCdataEnd.size();
            continue;
        }
        if (text.compare(i, close_tag.size(), close_tag) == 0) {
            return i;
        }
        ++i;
    }
    return std::string_view::npos;
}

// Parses attribute `attr_name` from an XML opening tag's attribute string, supporting
// single or double quotes and optional whitespace around '='.
std::string extract_attr_value(std::string_view tag_attrs, std::string_view attr_name) {
    size_t i = 0;
    const size_t n = tag_attrs.size();
    while (i < n) {
        while (i < n && (is_ascii_ws(tag_attrs[i]) || tag_attrs[i] == '/')) ++i;
        const size_t name_start = i;
        while (i < n && is_ident_char(tag_attrs[i])) ++i;
        const std::string_view cur_name = tag_attrs.substr(name_start, i - name_start);
        while (i < n && is_ascii_ws(tag_attrs[i])) ++i;
        if (i >= n || tag_attrs[i] != '=') {
            if (i == name_start) ++i;
            continue;
        }
        ++i;
        while (i < n && is_ascii_ws(tag_attrs[i])) ++i;
        if (i >= n) break;
        std::string_view raw_val;
        if (tag_attrs[i] == '"' || tag_attrs[i] == '\'') {
            const char q = tag_attrs[i++];
            const size_t vstart = i;
            while (i < n && tag_attrs[i] != q) ++i;
            raw_val = tag_attrs.substr(vstart, i - vstart);
            if (i < n) ++i;
        } else {
            const size_t vstart = i;
            while (i < n && !is_ascii_ws(tag_attrs[i]) && tag_attrs[i] != '/') ++i;
            raw_val = tag_attrs.substr(vstart, i - vstart);
        }
        if (cur_name == attr_name) {
            return xml_unescape_basic(raw_val);
        }
    }
    return {};
}

// Extracts parameter text from inside <param>...</param>. If the body consists solely of
// one or more <![CDATA[...]]> blocks (optionally surrounded by ASCII whitespace), returns
// the concatenated CDATA payloads verbatim; otherwise unescapes non-CDATA XML entities.
std::string extract_param_value(std::string_view raw_val) {
    constexpr std::string_view kCdataStart = "<![CDATA[";
    constexpr std::string_view kCdataEnd = "]]>";
    if (raw_val.find(kCdataStart) == std::string_view::npos) {
        return xml_unescape_basic(raw_val);
    }

    std::string cdata_only;
    std::string mixed;
    bool all_outer_ws = true;
    size_t pos = 0;
    while (pos < raw_val.size()) {
        const size_t cs = raw_val.find(kCdataStart, pos);
        if (cs == std::string_view::npos) {
            const std::string_view tail = raw_val.substr(pos);
            if (!trim_ws(tail).empty()) all_outer_ws = false;
            mixed.append(xml_unescape_basic(tail));
            break;
        }
        const std::string_view pre = raw_val.substr(pos, cs - pos);
        if (!trim_ws(pre).empty()) all_outer_ws = false;
        mixed.append(xml_unescape_basic(pre));
        const size_t ce = raw_val.find(kCdataEnd, cs + kCdataStart.size());
        if (ce == std::string_view::npos) {
            all_outer_ws = false;
            mixed.append(raw_val.substr(cs));
            break;
        }
        const std::string_view inner = raw_val.substr(cs + kCdataStart.size(), ce - (cs + kCdataStart.size()));
        cdata_only.append(inner);
        mixed.append(inner);
        pos = ce + kCdataEnd.size();
    }
    return all_outer_ws ? cdata_only : mixed;
}

uint32_t type_name_to_bit(std::string_view t) {
    if (t == "string") return kTyString;
    if (t == "integer") return kTyInteger;
    if (t == "number") return kTyNumber;
    if (t == "boolean") return kTyBoolean;
    if (t == "array") return kTyArray;
    if (t == "object") return kTyObject;
    if (t == "null") return kTyNull;
    return 0u;
}

uint32_t collect_schema_types(const JsonValue& schema) {
    if (!schema.is_object()) return 0u;
    uint32_t mask = 0u;
    if (const JsonValue* tv = schema.get("type")) {
        if (tv->is_string()) {
            mask |= type_name_to_bit(std::get<std::string>(tv->v));
        } else if (tv->is_array()) {
            for (const JsonValue& item : std::get<JsonArray>(tv->v)) {
                if (item.is_string()) mask |= type_name_to_bit(std::get<std::string>(item.v));
            }
        }
    }
    for (const char* comb : {"anyOf", "oneOf"}) {
        if (const JsonValue* cv = schema.get(comb); cv && cv->is_array()) {
            for (const JsonValue& sub : std::get<JsonArray>(cv->v)) {
                mask |= collect_schema_types(sub);
            }
        }
    }
    return mask;
}

ToolSchemaMap build_tool_schemas(const std::vector<std::string>& tools_json) {
    ToolSchemaMap out;
    for (const std::string& tj : tools_json) {
        JsonValue root;
        JsonParser parser(tj, 32u);
        if (!parser.parse(root) || !root.is_object()) continue;
        const JsonValue* fn_obj = &root;
        if (const JsonValue* nested = root.get("function"); nested && nested->is_object()) {
            fn_obj = nested;
        }
        const JsonValue* name_v = fn_obj->get("name");
        if (!name_v || !name_v->is_string()) continue;
        const std::string& fn_name = std::get<std::string>(name_v->v);
        const JsonValue* params_v = fn_obj->get("parameters");
        if (!params_v || !params_v->is_object()) continue;
        const JsonValue* props_v = params_v->get("properties");
        if (!props_v || !props_v->is_object()) continue;
        ParamSchemaMap pmap;
        for (const auto& [pname, pschema] : std::get<JsonObject>(props_v->v)) {
            const uint32_t mask = collect_schema_types(pschema);
            if (mask != 0u) pmap[pname] = mask;
        }
        if (!pmap.empty()) out[fn_name] = std::move(pmap);
    }
    return out;
}

bool is_valid_json_integer(std::string_view s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        return i + 1 == s.size();
    }
    if (s[i] < '1' || s[i] > '9') return false;
    ++i;
    while (i < s.size()) {
        if (s[i] < '0' || s[i] > '9') return false;
        ++i;
    }
    return true;
}

bool is_valid_json_number(std::string_view s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i == s.size();
}

std::string format_param_json_value(std::string_view val, uint32_t type_mask) {
    if (type_mask == 0u || type_mask == kTyString) {
        return json_quote(val);
    }
    const std::string_view t = trim_ws(val);
    if ((type_mask & kTyNull) && (t == "null" || t == "None")) {
        return "null";
    }
    if (type_mask & kTyBoolean) {
        if (t == "true" || t == "True") return "true";
        if (t == "false" || t == "False") return "false";
    }
    if ((type_mask & kTyInteger) && is_valid_json_integer(t)) {
        return std::string(t);
    }
    if ((type_mask & kTyNumber) && is_valid_json_number(t)) {
        return std::string(t);
    }
    if (type_mask & kTyArray) {
        JsonValue parsed;
        JsonParser p(t, 32u);
        if (p.parse(parsed) && parsed.is_array()) {
            return std::string(t);
        }
    }
    if (type_mask & kTyObject) {
        JsonValue parsed;
        JsonParser p(t, 32u);
        if (p.parse(parsed) && parsed.is_object()) {
            return std::string(t);
        }
    }
    return json_quote(val);
}

std::string make_call_id() {
    const uint64_t id = g_call_seq.fetch_add(1, std::memory_order_relaxed);
    return "call_" + std::to_string(id);
}

// Removes matching empty "<tool_call>...</tool_call>" wrappers left around parsed <function> blocks.
std::string strip_empty_tool_call_wrappers(std::string_view s) {
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t os = s.find(kOpen, pos);
        if (os == std::string_view::npos) {
            out.append(s.substr(pos));
            break;
        }
        const size_t ce = s.find(kClose, os + kOpen.size());
        if (ce != std::string_view::npos && trim_ws(s.substr(os + kOpen.size(), ce - (os + kOpen.size()))).empty()) {
            out.append(s.substr(pos, os - pos));
            pos = ce + kClose.size();
            continue;
        }
        out.append(s.substr(pos, os + kOpen.size() - pos));
        pos = os + kOpen.size();
    }
    return out;
}

} // namespace

ChatTemplateKind detect_chat_template_kind(std::string_view template_hint) {
    if (template_hint.find("<zyphra_tool_call>") != std::string_view::npos ||
        template_hint.find("enable_thinking == 'hybrid'") != std::string_view::npos) {
        return ChatTemplateKind::Zaya;
    }
    if (template_hint.find("<|im_start|>") != std::string_view::npos) {
        return ChatTemplateKind::ChatML;
    }
    if (template_hint.empty()) {
        return ChatTemplateKind::ChatML;
    }
    return ChatTemplateKind::Plain;
}

std::string render_chat_prompt(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts) {
    const ChatTemplateKind kind = (opts.kind == ChatTemplateKind::Auto)
                                      ? detect_chat_template_kind(opts.template_hint)
                                      : opts.kind;

    if (kind == ChatTemplateKind::Plain) {
        std::string out;
        if (!opts.bos_token.empty()) out.append(opts.bos_token);
        for (const ChatMessage& m : messages) {
            out.append(normalize_role(m.role));
            out.append(": ");
            out.append(m.content);
            out.push_back('\n');
        }
        if (opts.add_generation_prompt) out.append("assistant: ");
        return out;
    }

    if (kind == ChatTemplateKind::Zaya) {
        std::string out;
        if (!opts.bos_token.empty()) out.append(opts.bos_token);

        const bool first_is_sys = !messages.empty() && (normalize_role(messages[0].role) == "system");
        if (first_is_sys) {
            out.append("<|im_start|>system\n");
            out.append(messages[0].content);
            out.append("<|im_end|>\n");
        } else {
            out.append("<|im_start|>system\n<|im_end|>\n");
        }

        for (size_t i = 0; i < messages.size(); ++i) {
            const std::string role = normalize_role(messages[i].role);
            if (i == 0 && role == "system") continue;
            const std::string& raw_content = messages[i].content;
            if (role == "user" || role == "system") {
                out.append("<|im_start|>");
                out.append(role);
                out.push_back('\n');
                out.append(raw_content);
                out.append("<|im_end|>\n");
            } else if (role == "assistant") {
                out.append("<|im_start|>assistant\n");
                std::string content = raw_content;
                if (content.empty() && !messages[i].reasoning_content.empty()) {
                    content = messages[i].reasoning_content;
                }
                out.append(trim_ws(content));
                if (!messages[i].tool_calls.empty()) {
                    if (!content.empty()) out.push_back('\n');
                    for (const auto& tc : messages[i].tool_calls) {
                        out.append("<zyphra_tool_call>\n<function=");
                        out.append(tc.name);
                        out.append(">\n");
                        if (!tc.arguments_json.empty()) {
                            out.append("<parameter=arguments>\n");
                            out.append(tc.arguments_json);
                            out.append("\n</parameter>\n");
                        }
                        for (const auto& kv : tc.params) {
                            out.append("<parameter=");
                            out.append(kv.first);
                            out.append(">\n");
                            out.append(kv.second);
                            out.append("\n</parameter>\n");
                        }
                        out.append("</function>\n</zyphra_tool_call>\n");
                    }
                }
                out.append("<|im_end|>\n");
            } else if (role == "tool") {
                const bool prev_tool = (i > 0 && normalize_role(messages[i - 1].role) == "tool");
                const bool next_tool = (i + 1 < messages.size() && normalize_role(messages[i + 1].role) == "tool");
                if (!prev_tool) out.append("<|im_start|>user\n");
                out.append("<zyphra_tool_response>\n");
                out.append(raw_content);
                out.append("\n</zyphra_tool_response>\n");
                if (!next_tool) out.append("<|im_end|>\n");
            }
        }

        if (opts.add_generation_prompt) {
            out.append("<|im_start|>assistant\n");
            if (opts.enable_thinking == 0) {
                out.append(" thinking</think>\n\n");
            } else if (opts.enable_thinking == 1) {
                out.append(" thinking\n");
            } else {
                out.append(" thinking");
            }
        }
        return out;
    }

    // ChatML (matches MiniCPM5-Raw/chat_template.jinja).
    std::string out;
    if (!opts.bos_token.empty()) out.append(opts.bos_token);

    const bool first_is_sys = !messages.empty() && (normalize_role(messages[0].role) == "system");
    if (!opts.tools_json.empty()) {
        const std::string defs = format_tool_definitions(opts.tools_json);
        out.append("<|im_start|>system\n");
        if (first_is_sys) {
            const std::string& c0 = messages[0].content;
            const size_t sep = c0.find("<tool_def_sep>");
            if (sep != std::string::npos) {
                out.append(c0, 0, sep);
                out.append(defs);
                out.append(c0, sep + std::string_view("<tool_def_sep>").size());
            } else {
                out.append(c0);
                out.append("\n\n");
                out.append(defs);
            }
        } else {
            out.append(defs);
        }
        out.append("<|im_end|>\n");
    } else if (first_is_sys) {
        out.append("<|im_start|>system\n");
        out.append(messages[0].content);
        out.append("<|im_end|>\n");
    }

    for (size_t i = 0; i < messages.size(); ++i) {
        const std::string role = normalize_role(messages[i].role);
        if (i == 0 && role == "system") continue;
        const std::string& raw_content = messages[i].content;

        if (role == "user" || role == "system") {
            out.append("<|im_start|>");
            out.append(role);
            out.push_back('\n');
            out.append(raw_content);
            out.append("<|im_end|>\n");
        } else if (role == "assistant") {
            std::string reasoning = messages[i].reasoning_content;
            std::string content = raw_content;
            if (reasoning.empty()) {
                const size_t close_pos = content.find("</think>");
                if (close_pos != std::string::npos) {
                    std::string before = content.substr(0, close_pos);
                    const size_t open_pos = before.rfind("<think>");
                    if (open_pos != std::string::npos) {
                        before = before.substr(open_pos + std::string_view("<think>").size());
                    }
                    reasoning = strip_newlines(before);
                    content = lstrip_newlines(std::string_view(content).substr(close_pos + std::string_view("</think>").size()));
                }
            }
            if (!reasoning.empty()) {
                out.append("<|im_start|>assistant\n<think>\n");
                out.append(strip_newlines(reasoning));
                out.append("\n</think>\n\n");
                out.append(lstrip_newlines(content));
            } else if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                out.append(lstrip_newlines(content));
            } else {
                out.append("<|im_start|>assistant\n");
                out.append(content);
            }
            if (!messages[i].tool_calls.empty()) {
                for (size_t ti = 0; ti < messages[i].tool_calls.size(); ++ti) {
                    if ((ti == 0 && !content.empty()) || ti > 0) out.push_back('\n');
                    out.append(format_tool_call_xml(messages[i].tool_calls[ti]));
                }
            }
            out.append("<|im_end|>\n");
        } else if (role == "tool") {
            const bool prev_tool = (i > 0 && normalize_role(messages[i - 1].role) == "tool");
            const bool next_tool = (i + 1 < messages.size() && normalize_role(messages[i + 1].role) == "tool");
            if (!prev_tool) out.append("<|im_start|>user");
            out.append("\n<tool_response>\n");
            out.append(raw_content);
            out.append("\n</tool_response>");
            if (!next_tool) out.append("<|im_end|>\n");
        }
    }

    if (opts.add_generation_prompt) {
        out.append("<|im_start|>assistant\n");
        if (opts.enable_thinking == 0) {
            out.append("<think>\n\n</think>\n\n");
        } else if (opts.enable_thinking == 1) {
            out.append("<think>\n");
        }
    }
    return out;
}

size_t parse_xml_tool_calls(std::string_view text,
                            const std::vector<std::string>& tools_json,
                            std::string& cleaned_text,
                            std::vector<ToolCallItem>& out_calls) {
    cleaned_text.clear();
    out_calls.clear();
    constexpr std::string_view kFnTag = "function";
    constexpr std::string_view kCloseFn = "</function>";
    constexpr std::string_view kCdataStart = "<![CDATA[";
    constexpr std::string_view kCdataEnd = "]]>";

    const ToolSchemaMap schemas = build_tool_schemas(tools_json);

    size_t pos = 0;
    while (pos < text.size()) {
        size_t fn_start = std::string_view::npos;
        size_t scan = pos;
        while (scan < text.size()) {
            const size_t lt = text.find('<', scan);
            if (lt == std::string_view::npos) break;
            if (starts_with_tag_open(text, lt, kFnTag)) {
                fn_start = lt;
                break;
            }
            scan = lt + 1;
        }
        if (fn_start == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }

        const size_t attrs_start = fn_start + 1 + kFnTag.size();
        bool fn_self_closing = false;
        const size_t tag_end = find_tag_end(text, attrs_start, fn_self_closing);
        if (tag_end == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }
        const std::string_view fn_attrs = text.substr(attrs_start, tag_end - attrs_start);
        size_t next_pos = tag_end + 1;
        std::string_view body;
        if (!fn_self_closing) {
            const size_t fn_end = find_close_tag_cdata_aware(text, tag_end + 1, kCloseFn);
            if (fn_end == std::string_view::npos) {
                cleaned_text.append(text.substr(pos));
                break;
            }
            body = text.substr(tag_end + 1, fn_end - (tag_end + 1));
            next_pos = fn_end + kCloseFn.size();
        }

        ToolCallItem item;
        item.call_id = make_call_id();
        item.name = extract_attr_value(fn_attrs, "name");
        if (item.name.empty()) {
            cleaned_text.append(text.substr(pos, next_pos - pos));
            pos = next_pos;
            continue;
        }

        cleaned_text.append(text.substr(pos, fn_start - pos));

        size_t ppos = 0;
        while (ppos < body.size()) {
            const size_t lt = body.find('<', ppos);
            if (lt == std::string_view::npos) break;
            if (body.compare(lt, kCdataStart.size(), kCdataStart) == 0) {
                const size_t ce = body.find(kCdataEnd, lt + kCdataStart.size());
                if (ce == std::string_view::npos) break;
                ppos = ce + kCdataEnd.size();
                continue;
            }
            std::string_view ptag;
            if (starts_with_tag_open(body, lt, "param")) {
                ptag = "param";
            } else if (starts_with_tag_open(body, lt, "parameter")) {
                ptag = "parameter";
            } else {
                ppos = lt + 1;
                continue;
            }
            const size_t pattrs_start = lt + 1 + ptag.size();
            bool p_self_closing = false;
            const size_t pt = find_tag_end(body, pattrs_start, p_self_closing);
            if (pt == std::string_view::npos) break;
            const std::string_view pattrs = body.substr(pattrs_start, pt - pattrs_start);
            const std::string pname = extract_attr_value(pattrs, "name");
            if (p_self_closing) {
                if (!pname.empty()) item.params.emplace_back(pname, std::string());
                ppos = pt + 1;
                continue;
            }
            const std::string close_tag = "</" + std::string(ptag) + ">";
            const size_t val_start = pt + 1;
            const size_t pe = find_close_tag_cdata_aware(body, val_start, close_tag);
            if (pe == std::string_view::npos) break;
            const std::string_view raw_val = body.substr(val_start, pe - val_start);
            if (!pname.empty()) {
                item.params.emplace_back(pname, extract_param_value(raw_val));
            }
            ppos = pe + close_tag.size();
        }

        const ParamSchemaMap* pschema = nullptr;
        if (auto sit = schemas.find(item.name); sit != schemas.end()) {
            pschema = &sit->second;
        }
        std::string args = "{";
        for (size_t i = 0; i < item.params.size(); ++i) {
            if (i > 0) args.push_back(',');
            args.append(json_quote(item.params[i].first));
            args.push_back(':');
            uint32_t tmask = 0u;
            if (pschema) {
                if (auto pit = pschema->find(item.params[i].first); pit != pschema->end()) {
                    tmask = pit->second;
                }
            }
            args.append(format_param_json_value(item.params[i].second, tmask));
        }
        args.push_back('}');
        item.arguments_json = std::move(args);

        out_calls.push_back(std::move(item));
        pos = next_pos;
    }
    if (!out_calls.empty()) {
        cleaned_text = strip_empty_tool_call_wrappers(cleaned_text);
    }
    return out_calls.size();
}

size_t parse_xml_tool_calls(std::string_view text,
                            std::string& cleaned_text,
                            std::vector<ToolCallItem>& out_calls) {
    static const std::vector<std::string> kNoTools;
    return parse_xml_tool_calls(text, kNoTools, cleaned_text, out_calls);
}

} // namespace loom
