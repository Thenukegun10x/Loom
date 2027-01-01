#include "loom/chat_template.hpp"
#include "loom/json_writer.hpp"
#include "io/loom_json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <ctime>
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
    return is_ascii_ws(c) || c == '/' || c == '>' || c == '=';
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

// Removes matching empty "<tool_call>...</tool_call>" or "<zyphra_tool_call>...</zyphra_tool_call>"
// wrappers left around parsed <function> blocks.
std::string strip_empty_tool_call_wrappers(std::string_view s) {
    constexpr std::pair<std::string_view, std::string_view> kWrappers[] = {
        {"<tool_call>", "</tool_call>"},
        {"<zyphra_tool_call>", "</zyphra_tool_call>"},
    };
    std::string cur(s);
    for (const auto& [kOpen, kClose] : kWrappers) {
        std::string out;
        out.reserve(cur.size());
        size_t pos = 0;
        while (pos < cur.size()) {
            const size_t os = cur.find(kOpen, pos);
            if (os == std::string::npos) {
                out.append(cur, pos, std::string::npos);
                break;
            }
            const size_t ce = cur.find(kClose, os + kOpen.size());
            if (ce != std::string::npos &&
                trim_ws(std::string_view(cur).substr(os + kOpen.size(), ce - (os + kOpen.size()))).empty()) {
                out.append(cur, pos, os - pos);
                pos = ce + kClose.size();
                continue;
            }
            out.append(cur, pos, os + kOpen.size() - pos);
            pos = os + kOpen.size();
        }
        cur = std::move(out);
    }
    return cur;
}

std::string json_compact_value(const JsonValue& val) {
    if (val.is_null()) return "null";
    if (val.is_bool()) return std::get<bool>(val.v) ? "true" : "false";
    if (val.is_number()) {
        const double d = std::get<double>(val.v);
        char buf[64];
        if (d == static_cast<double>(static_cast<int64_t>(d)) && d > -1e15 && d < 1e15) {
            std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(d));
        } else {
            std::snprintf(buf, sizeof(buf), "%.12g", d);
        }
        return buf;
    }
    if (val.is_string()) return json_quote(std::get<std::string>(val.v));
    if (val.is_array()) {
        const auto& arr = std::get<JsonArray>(val.v);
        std::string out = "[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            out.append(json_compact_value(arr[i]));
        }
        out.push_back(']');
        return out;
    }
    const auto& obj = std::get<JsonObject>(val.v);
    std::vector<std::string> keys;
    keys.reserve(obj.size());
    for (const auto& [k, _] : obj) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    std::string out = "{";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append(json_quote(keys[i]));
        out.push_back(':');
        out.append(json_compact_value(obj.at(keys[i])));
    }
    out.push_back('}');
    return out;
}

void append_zaya_extra_keys(std::string& out,
                            const JsonObject& obj,
                            const std::vector<std::string_view>& handled) {
    std::vector<std::string> keys;
    for (const auto& [k, _] : obj) {
        bool skip = false;
        for (std::string_view hk : handled) {
            if (k == hk) { skip = true; break; }
        }
        if (!skip) keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end());
    for (const std::string& k : keys) {
        const JsonValue& v = obj.at(k);
        out.append("\n<");
        out.append(k);
        out.push_back('>');
        if (v.is_object() || v.is_array()) {
            out.append(json_compact_value(v));
        } else if (v.is_string()) {
            out.append(std::get<std::string>(v.v));
        } else {
            out.append(json_compact_value(v));
        }
        out.append("</");
        out.append(k);
        out.push_back('>');
    }
}

std::string format_zaya_tool_definitions(const std::vector<std::string>& tools_json) {
    std::string out = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const std::string& tj : tools_json) {
        JsonValue root;
        JsonParser parser(tj, 32u);
        if (!parser.parse(root) || !root.is_object()) {
            out.push_back('\n');
            out.append(tj);
            continue;
        }
        const JsonValue* tool_v = &root;
        if (const JsonValue* fn_v = root.get("function"); fn_v && fn_v->is_object()) {
            tool_v = fn_v;
        }
        const auto& tool_obj = std::get<JsonObject>(tool_v->v);
        out.append("\n<function>\n<name>");
        if (const JsonValue* nv = tool_v->get("name"); nv && nv->is_string()) {
            out.append(std::get<std::string>(nv->v));
        }
        out.append("</name>");
        if (const JsonValue* dv = tool_v->get("description"); dv && dv->is_string()) {
            out.append("\n<description>");
            out.append(trim_ws(std::get<std::string>(dv->v)));
            out.append("</description>");
        }
        out.append("\n<parameters>");
        if (const JsonValue* pv = tool_v->get("parameters"); pv && pv->is_object()) {
            if (const JsonValue* props_v = pv->get("properties"); props_v && props_v->is_object()) {
                const auto& props = std::get<JsonObject>(props_v->v);
                std::vector<std::string> pnames;
                pnames.reserve(props.size());
                for (const auto& [pn, _] : props) pnames.push_back(pn);
                std::sort(pnames.begin(), pnames.end());
                for (const std::string& pn : pnames) {
                    const JsonValue& pf = props.at(pn);
                    out.append("\n<parameter>\n<name>");
                    out.append(pn);
                    out.append("</name>");
                    if (pf.is_object()) {
                        if (const JsonValue* tv = pf.get("type")) {
                            out.append("\n<type>");
                            out.append(tv->is_string() ? std::get<std::string>(tv->v) : json_compact_value(*tv));
                            out.append("</type>");
                        }
                        if (const JsonValue* pd = pf.get("description"); pd && pd->is_string()) {
                            out.append("\n<description>");
                            out.append(trim_ws(std::get<std::string>(pd->v)));
                            out.append("</description>");
                        }
                        if (const JsonValue* ev = pf.get("enum")) {
                            out.append("\n<enum>");
                            out.append(json_compact_value(*ev));
                            out.append("</enum>");
                        }
                        append_zaya_extra_keys(out, std::get<JsonObject>(pf.v), {"name", "type", "description", "enum"});
                    }
                    out.append("\n</parameter>");
                }
            }
            append_zaya_extra_keys(out, std::get<JsonObject>(pv->v), {"type", "properties", "required"});
            if (const JsonValue* req_v = pv->get("required")) {
                out.append("\n<required>");
                out.append(json_compact_value(*req_v));
                out.append("</required>");
            }
        }
        out.append("\n</parameters>");
        append_zaya_extra_keys(out, tool_obj, {"type", "name", "description", "parameters"});
        out.append("\n</function>");
    }
    out.append(
        "\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<zyphra_tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</zyphra_tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <zyphra_tool_call></zyphra_tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>");
    return out;
}

std::string strip_one_edge_newline(std::string_view s) {
    if (s.size() >= 2 && s[0] == '\r' && s[1] == '\n') s.remove_prefix(2);
    else if (!s.empty() && s[0] == '\n') s.remove_prefix(1);
    if (s.size() >= 2 && s[s.size() - 2] == '\r' && s[s.size() - 1] == '\n') s.remove_suffix(2);
    else if (!s.empty() && s[s.size() - 1] == '\n') s.remove_suffix(1);
    return std::string(s);
}

std::string extract_eq_tag_name(std::string_view after_tag_eq) {
    std::string_view name = trim_ws(after_tag_eq);
    if (!name.empty() && (name.back() == '/')) {
        name = trim_ws(name.substr(0, name.size() - 1));
    }
    if (name.size() >= 2 &&
        ((name.front() == '"' && name.back() == '"') || (name.front() == '\'' && name.back() == '\''))) {
        name = name.substr(1, name.size() - 2);
    }
    return xml_unescape_basic(name);
}

bool is_py_ident_start(char c) {
    return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}

bool is_py_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-';
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool parse_hex4(std::string_view s, size_t pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (size_t i = 0; i < 4; ++i) {
        const char c = s[pos + i];
        uint32_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(10 + c - 'A');
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

bool parse_py_string(std::string_view s, size_t& pos, std::string& out) {
    out.clear();
    if (pos >= s.size() || (s[pos] != '\'' && s[pos] != '"')) return false;
    const char q = s[pos];
    const bool triple = (pos + 2 < s.size() && s[pos + 1] == q && s[pos + 2] == q);
    pos += triple ? 3 : 1;
    while (pos < s.size()) {
        if (triple) {
            if (pos + 2 < s.size() && s[pos] == q && s[pos + 1] == q && s[pos + 2] == q) {
                pos += 3;
                return true;
            }
        } else if (s[pos] == q) {
            ++pos;
            return true;
        }
        if (s[pos] == '\\' && pos + 1 < s.size()) {
            const char e = s[pos + 1];
            if (e == 'n') { out.push_back('\n'); pos += 2; continue; }
            if (e == 'r') { out.push_back('\r'); pos += 2; continue; }
            if (e == 't') { out.push_back('\t'); pos += 2; continue; }
            if (e == 'b') { out.push_back('\b'); pos += 2; continue; }
            if (e == 'f') { out.push_back('\f'); pos += 2; continue; }
            if (e == '\\' || e == '\'' || e == '"' || e == '/') { out.push_back(e); pos += 2; continue; }
            if (e == 'u') {
                uint32_t cp = 0;
                if (parse_hex4(s, pos + 2, cp)) {
                    pos += 6;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t low = 0;
                        if (parse_hex4(s, pos + 2, low) && low >= 0xDC00u && low <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            pos += 6;
                        }
                    }
                    append_utf8_codepoint(out, cp);
                    continue;
                }
            }
            out.push_back('\\');
            out.push_back(e);
            pos += 2;
            continue;
        }
        out.push_back(s[pos++]);
    }
    return false;
}

void skip_ws(std::string_view s, size_t& pos) {
    while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
}

bool parse_py_value_to_json(std::string_view s, size_t& pos, std::string& json_out, std::string& raw_out,
                            uint32_t depth = 0) {
    if (depth > 32u) return false;
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    const char c = s[pos];
    if (c == '\'' || c == '"') {
        if (!parse_py_string(s, pos, raw_out)) return false;
        json_out = json_quote(raw_out);
        return true;
    }
    if (c == '[' || c == '(') {
        const char close_ch = (c == '[') ? ']' : ')';
        ++pos;
        std::string arr = "[";
        bool first = true;
        while (pos < s.size()) {
            skip_ws(s, pos);
            if (pos >= s.size()) return false;
            if (s[pos] == close_ch) {
                ++pos;
                arr.push_back(']');
                raw_out = arr;
                json_out = std::move(arr);
                return true;
            }
            if (!first) {
                if (s[pos] != ',') return false;
                ++pos;
                skip_ws(s, pos);
                if (pos < s.size() && s[pos] == close_ch) {
                    ++pos;
                    arr.push_back(']');
                    raw_out = arr;
                    json_out = std::move(arr);
                    return true;
                }
            }
            std::string ej, er;
            if (!parse_py_value_to_json(s, pos, ej, er, depth + 1u)) return false;
            if (!first) arr.push_back(',');
            arr.append(ej);
            first = false;
        }
        return false;
    }
    if (c == '{') {
        ++pos;
        std::string obj = "{";
        bool first = true;
        while (pos < s.size()) {
            skip_ws(s, pos);
            if (pos >= s.size()) return false;
            if (s[pos] == '}') {
                ++pos;
                obj.push_back('}');
                raw_out = obj;
                json_out = std::move(obj);
                return true;
            }
            if (!first) {
                if (s[pos] != ',') return false;
                ++pos;
                skip_ws(s, pos);
                if (pos < s.size() && s[pos] == '}') {
                    ++pos;
                    obj.push_back('}');
                    raw_out = obj;
                    json_out = std::move(obj);
                    return true;
                }
            }
            std::string key;
            if (s[pos] == '\'' || s[pos] == '"') {
                if (!parse_py_string(s, pos, key)) return false;
            } else {
                const size_t ks = pos;
                while (pos < s.size() && is_py_ident_char(s[pos])) ++pos;
                if (pos == ks) return false;
                key.assign(s.substr(ks, pos - ks));
            }
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            std::string vj, vr;
            if (!parse_py_value_to_json(s, pos, vj, vr, depth + 1u)) return false;
            if (!first) obj.push_back(',');
            obj.append(json_quote(key));
            obj.push_back(':');
            obj.append(vj);
            first = false;
        }
        return false;
    }
    const size_t start = pos;
    while (pos < s.size() && !is_ascii_ws(s[pos]) && s[pos] != ',' && s[pos] != ')' &&
           s[pos] != ']' && s[pos] != '}') {
        ++pos;
    }
    if (pos == start) return false;
    const std::string_view tok = s.substr(start, pos - start);
    raw_out.assign(tok);
    if (tok == "True" || tok == "true") { json_out = "true"; return true; }
    if (tok == "False" || tok == "false") { json_out = "false"; return true; }
    if (tok == "None" || tok == "null") { json_out = "null"; return true; }
    if (is_valid_json_number(tok)) { json_out.assign(tok); return true; }
    json_out = json_quote(tok);
    return true;
}

bool parse_lfm2_call_list(std::string_view body, const ToolSchemaMap& schemas,
                          std::vector<ToolCallItem>& out_calls) {
    size_t pos = 0;
    skip_ws(body, pos);
    bool bracketed = false;
    if (pos < body.size() && body[pos] == '[') {
        bracketed = true;
        ++pos;
    }
    std::vector<ToolCallItem> parsed;
    while (pos < body.size()) {
        skip_ws(body, pos);
        if (pos >= body.size()) break;
        if (bracketed && body[pos] == ']') {
            ++pos;
            break;
        }
        if (body[pos] == ',') {
            ++pos;
            continue;
        }
        const size_t ns = pos;
        if (!is_py_ident_start(body[pos])) return false;
        ++pos;
        while (pos < body.size() && is_py_ident_char(body[pos])) ++pos;
        std::string fname(body.substr(ns, pos - ns));
        skip_ws(body, pos);
        if (pos >= body.size() || body[pos] != '(') return false;
        ++pos;

        ToolCallItem item;
        item.call_id = make_call_id();
        item.name = std::move(fname);
        const ParamSchemaMap* pschema = nullptr;
        if (auto sit = schemas.find(item.name); sit != schemas.end()) pschema = &sit->second;

        std::string args = "{";
        bool first_arg = true;
        bool closed = false;
        while (pos < body.size()) {
            skip_ws(body, pos);
            if (pos >= body.size()) return false;
            if (body[pos] == ')') {
                ++pos;
                closed = true;
                break;
            }
            if (!first_arg) {
                if (body[pos] != ',') return false;
                ++pos;
                skip_ws(body, pos);
                if (pos < body.size() && body[pos] == ')') {
                    ++pos;
                    closed = true;
                    break;
                }
            }
            const size_t as = pos;
            if (pos >= body.size() || !is_py_ident_start(body[pos])) return false;
            ++pos;
            while (pos < body.size() && is_py_ident_char(body[pos])) ++pos;
            std::string aname(body.substr(as, pos - as));
            skip_ws(body, pos);
            if (pos >= body.size() || body[pos] != '=') return false;
            ++pos;
            std::string vjson, vraw;
            if (!parse_py_value_to_json(body, pos, vjson, vraw)) return false;
            if (pschema) {
                if (auto pit = pschema->find(aname); pit != pschema->end()) {
                    const uint32_t tm = pit->second;
                    if (!vjson.empty() && vjson.front() == '"' && (tm & kTyString) == 0u && tm != 0u) {
                        vjson = format_param_json_value(vraw, tm);
                    }
                }
            }
            if (!first_arg) args.push_back(',');
            args.append(json_quote(aname));
            args.push_back(':');
            args.append(vjson);
            item.params.emplace_back(std::move(aname), std::move(vraw));
            first_arg = false;
        }
        if (!closed) return false;
        args.push_back('}');
        item.arguments_json = std::move(args);
        parsed.push_back(std::move(item));
    }
    if (parsed.empty()) return false;
    for (auto& it : parsed) out_calls.push_back(std::move(it));
    return true;
}

std::string format_lfm2_arg_value(const JsonValue& v) {
    if (v.is_string()) return "'" + std::get<std::string>(v.v) + "'";
    if (v.is_object() || v.is_array()) return json_compact_value(v);
    if (v.is_bool()) return std::get<bool>(v.v) ? "true" : "false";
    if (v.is_null()) return "null";
    return json_compact_value(v);
}

std::string format_lfm2_tool_calls(const std::vector<ToolCallItem>& calls) {
    std::string out = "<|tool_call_start|>[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.append(", ");
        const auto& tc = calls[i];
        out.append(tc.name);
        out.push_back('(');
        bool wrote = false;
        if (!tc.arguments_json.empty()) {
            JsonValue parsed;
            JsonParser ap(tc.arguments_json, 32u);
            if (ap.parse(parsed) && parsed.is_object()) {
                const auto& obj = std::get<JsonObject>(parsed.v);
                std::vector<std::string> keys;
                keys.reserve(obj.size());
                for (const auto& [k, _] : obj) keys.push_back(k);
                std::sort(keys.begin(), keys.end());
                for (size_t ki = 0; ki < keys.size(); ++ki) {
                    if (ki > 0) out.append(", ");
                    out.append(keys[ki]);
                    out.push_back('=');
                    out.append(format_lfm2_arg_value(obj.at(keys[ki])));
                }
                wrote = true;
            }
        }
        if (!wrote) {
            for (size_t pi = 0; pi < tc.params.size(); ++pi) {
                if (pi > 0) out.append(", ");
                out.append(tc.params[pi].first);
                out.append("='");
                out.append(tc.params[pi].second);
                out.push_back('\'');
            }
        }
        out.push_back(')');
    }
    out.append("]<|tool_call_end|>");
    return out;
}

std::string json_tojson_value(const JsonValue& val) {
    if (val.is_null()) return "null";
    if (val.is_bool()) return std::get<bool>(val.v) ? "true" : "false";
    if (val.is_string()) return json_quote(std::get<std::string>(val.v));
    if (val.is_number()) return json_compact_value(val);
    if (val.is_array()) {
        const auto& arr = std::get<JsonArray>(val.v);
        std::string out = "[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.append(", ");
            out.append(json_tojson_value(arr[i]));
        }
        out.push_back(']');
        return out;
    }
    const auto& obj = std::get<JsonObject>(val.v);
    std::vector<std::string> keys;
    keys.reserve(obj.size());
    for (const auto& [k, _] : obj) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    std::string out = "{";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) out.append(", ");
        out.append(json_quote(keys[i]));
        out.append(": ");
        out.append(json_tojson_value(obj.at(keys[i])));
    }
    out.push_back('}');
    return out;
}

bool json_is_truthy(const JsonValue* v) {
    if (!v || v->is_null()) return false;
    if (v->is_bool()) return std::get<bool>(v->v);
    if (v->is_string()) return !std::get<std::string>(v->v).empty();
    if (v->is_number()) return std::get<double>(v->v) != 0.0;
    if (v->is_array()) return !std::get<JsonArray>(v->v).empty();
    return !std::get<JsonObject>(v->v).empty();
}

std::string format_lfm3_tool_json(const std::string& tj, bool& skip_deferred) {
    skip_deferred = false;
    JsonValue root;
    JsonParser parser(tj, 32u);
    if (!parser.parse(root) || !root.is_object()) {
        return tj;
    }
    const JsonValue* fn_v = &root;
    if (const JsonValue* nested = root.get("function"); nested && nested->is_object()) {
        fn_v = nested;
    }
    if (json_is_truthy(fn_v->get("defer_loading")) || json_is_truthy(root.get("defer_loading"))) {
        skip_deferred = true;
        return {};
    }
    const auto& obj = std::get<JsonObject>(fn_v->v);
    std::vector<std::string> keys;
    keys.reserve(obj.size());
    for (const auto& [k, _] : obj) {
        if (k != "defer_loading") keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end());
    std::string out = "{";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) out.append(", ");
        out.append(json_quote(keys[i]));
        out.append(": ");
        out.append(json_tojson_value(obj.at(keys[i])));
    }
    out.push_back('}');
    return out;
}

std::string format_lfm3_tool_calls(const std::vector<ToolCallItem>& calls) {
    std::string out;
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.append("\n\n");
        const auto& tc = calls[i];
        out.append("<tool_call>\n<function=");
        out.append(tc.name);
        out.append(">\n");
        bool wrote = false;
        if (!tc.arguments_json.empty()) {
            JsonValue parsed;
            JsonParser ap(tc.arguments_json, 32u);
            if (ap.parse(parsed) && parsed.is_object()) {
                const auto& obj = std::get<JsonObject>(parsed.v);
                std::vector<std::string> keys;
                keys.reserve(obj.size());
                for (const auto& [k, _] : obj) keys.push_back(k);
                std::sort(keys.begin(), keys.end());
                for (const std::string& k : keys) {
                    const JsonValue& v = obj.at(k);
                    out.append("<parameter=");
                    out.append(k);
                    out.append(">\n");
                    if (v.is_string()) {
                        out.append(std::get<std::string>(v.v));
                    } else if (v.is_bool()) {
                        out.append(std::get<bool>(v.v) ? "true" : "false");
                    } else if (v.is_null()) {
                        out.append("null");
                    } else {
                        out.append(json_tojson_value(v));
                    }
                    out.append("\n</parameter>\n");
                }
                wrote = true;
            }
        }
        if (!wrote) {
            for (const auto& kv : tc.params) {
                out.append("<parameter=");
                out.append(kv.first);
                out.append(">\n");
                out.append(kv.second);
                out.append("\n</parameter>\n");
            }
        }
        out.append("</function>\n</tool_call>");
    }
    return out;
}

bool lfm3_default_enable_thinking(std::string_view hint) {
    return hint.find("enable_thinking | default(false)") == std::string_view::npos;
}

void append_dory2_extra_keys(std::string& out, const JsonValue& dict,
                             const std::vector<std::string_view>& handled) {
    if (!dict.is_object()) return;
    const auto& obj = std::get<JsonObject>(dict.v);
    for (const auto& [k, v] : obj) {
        bool is_handled = false;
        for (std::string_view hk : handled) {
            if (k == hk) { is_handled = true; break; }
        }
        if (is_handled) continue;
        out.append("\n<");
        out.append(k);
        out.push_back('>');
        if (v.is_object() || v.is_array()) {
            out.append(json_tojson_value(v));
        } else if (v.is_string()) {
            out.append(std::get<std::string>(v.v));
        } else if (v.is_bool()) {
            out.append(std::get<bool>(v.v) ? "True" : "False");
        } else if (v.is_null()) {
            out.append("None");
        } else {
            out.append(json_compact_value(v));
        }
        out.append("</");
        out.append(k);
        out.push_back('>');
    }
}

std::string format_dory2_tools_block(const std::vector<std::string>& tools_json) {
    std::string out = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const std::string& tj : tools_json) {
        JsonValue root;
        JsonParser parser(tj, 32u);
        if (!parser.parse(root) || !root.is_object()) continue;
        const JsonValue* fn_v = &root;
        if (const JsonValue* nested = root.get("function"); nested && nested->is_object()) {
            fn_v = nested;
        }
        const JsonValue* name_v = fn_v->get("name");
        const std::string name = (name_v && name_v->is_string()) ? std::get<std::string>(name_v->v) : std::string();
        out.append("\n<function>\n<name>");
        out.append(name);
        out.append("</name>");
        if (const JsonValue* desc_v = fn_v->get("description"); desc_v && desc_v->is_string()) {
            out.append("\n<description>");
            out.append(trim_ws(std::get<std::string>(desc_v->v)));
            out.append("</description>");
        }
        out.append("\n<parameters>");
        const JsonValue* params_v = fn_v->get("parameters");
        if (params_v && params_v->is_object()) {
            if (const JsonValue* props_v = params_v->get("properties"); props_v && props_v->is_object()) {
                for (const auto& [pname, pf] : std::get<JsonObject>(props_v->v)) {
                    out.append("\n<parameter>\n<name>");
                    out.append(pname);
                    out.append("</name>");
                    if (pf.is_object()) {
                        if (const JsonValue* tv = pf.get("type")) {
                            out.append("\n<type>");
                            out.append(tv->is_string() ? std::get<std::string>(tv->v) : json_compact_value(*tv));
                            out.append("</type>");
                        }
                        if (const JsonValue* dv = pf.get("description"); dv && dv->is_string()) {
                            out.append("\n<description>");
                            out.append(trim_ws(std::get<std::string>(dv->v)));
                            out.append("</description>");
                        }
                        if (const JsonValue* ev = pf.get("enum")) {
                            out.append("\n<enum>");
                            out.append(json_tojson_value(*ev));
                            out.append("</enum>");
                        }
                        append_dory2_extra_keys(out, pf, {"name", "type", "description", "enum"});
                    }
                    out.append("\n</parameter>");
                }
            }
            append_dory2_extra_keys(out, *params_v, {"type", "properties", "required"});
            if (const JsonValue* req_v = params_v->get("required")) {
                out.append("\n<required>");
                out.append(json_tojson_value(*req_v));
                out.append("</required>");
            }
        }
        out.append("\n</parameters>");
        append_dory2_extra_keys(out, *fn_v, {"type", "name", "description", "parameters"});
        out.append("\n</function>");
    }
    out.append(
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
        "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>");
    return out;
}

std::string format_dory2_tool_calls(const std::vector<ToolCallItem>& calls) {
    std::string out;
    for (const auto& tc : calls) {
        out.append("<tool_call>\n<function=");
        out.append(tc.name);
        out.append(">\n");
        bool wrote = false;
        if (!tc.arguments_json.empty()) {
            JsonValue parsed;
            JsonParser ap(tc.arguments_json, 32u);
            if (ap.parse(parsed) && parsed.is_object()) {
                const auto& obj = std::get<JsonObject>(parsed.v);
                std::vector<std::string> keys;
                keys.reserve(obj.size());
                for (const auto& [k, _] : obj) keys.push_back(k);
                std::sort(keys.begin(), keys.end());
                for (const std::string& k : keys) {
                    const JsonValue& v = obj.at(k);
                    out.append("<parameter=");
                    out.append(k);
                    out.append(">\n");
                    if (v.is_string()) {
                        out.append(std::get<std::string>(v.v));
                    } else if (v.is_bool()) {
                        out.append(std::get<bool>(v.v) ? "True" : "False");
                    } else if (v.is_null()) {
                        out.append("None");
                    } else if (v.is_object() || v.is_array()) {
                        out.append(json_tojson_value(v));
                    } else {
                        out.append(json_compact_value(v));
                    }
                    out.append("\n</parameter>\n");
                }
                wrote = true;
            }
        }
        if (!wrote) {
            for (const auto& kv : tc.params) {
                out.append("<parameter=");
                out.append(kv.first);
                out.append(">\n");
                out.append(kv.second);
                out.append("\n</parameter>\n");
            }
        }
        out.append("</function>\n</tool_call>\n");
    }
    return out;
}

std::string format_inkling2_tool_declare(const std::vector<std::string>& tools_json) {
    std::string out = "<|message_system|>tool_declare<|content_xml|>[";
    for (size_t i = 0; i < tools_json.size(); ++i) {
        if (i > 0) out.push_back(',');
        JsonValue root;
        JsonParser parser(tools_json[i], 32u);
        if (!parser.parse(root) || !root.is_object()) {
            out.append(tools_json[i]);
            continue;
        }
        const JsonValue* fn_v = &root;
        if (const JsonValue* nested = root.get("function"); nested && nested->is_object()) {
            fn_v = nested;
        }
        const std::string desc = (fn_v->get("description") && fn_v->get("description")->is_string())
                                     ? std::get<std::string>(fn_v->get("description")->v)
                                     : std::string();
        const std::string name = (fn_v->get("name") && fn_v->get("name")->is_string())
                                     ? std::get<std::string>(fn_v->get("name")->v)
                                     : std::string();
        const std::string params = (fn_v->get("parameters") && fn_v->get("parameters")->is_object())
                                       ? json_compact_value(*fn_v->get("parameters"))
                                       : std::string("{}");
        const std::string type = (root.get("type") && root.get("type")->is_string() &&
                                  !std::get<std::string>(root.get("type")->v).empty())
                                     ? std::get<std::string>(root.get("type")->v)
                                     : std::string("function");
        out.append("{\"description\":");
        out.append(json_quote(desc));
        out.append(",\"name\":");
        out.append(json_quote(name));
        out.append(",\"parameters\":");
        out.append(params);
        out.append(",\"type\":");
        out.append(json_quote(type));
        out.push_back('}');
    }
    out.append("]<|end_message|>");
    return out;
}

std::string format_inkling2_tool_call(const ToolCallItem& tc) {
    std::string out = "<|message_model|>";
    out.append(tc.name);
    out.append("<|content_invoke_tool_json|>{\"name\":");
    out.append(json_quote(tc.name));
    out.append(",\"args\":");
    bool wrote = false;
    if (!tc.arguments_json.empty()) {
        JsonValue parsed;
        JsonParser ap(tc.arguments_json, 32u);
        if (ap.parse(parsed) && parsed.is_object()) {
            out.append(json_compact_value(parsed));
            wrote = true;
        }
    }
    if (!wrote) {
        out.push_back('{');
        for (size_t i = 0; i < tc.params.size(); ++i) {
            if (i > 0) out.push_back(',');
            out.append(json_quote(tc.params[i].first));
            out.push_back(':');
            out.append(json_quote(tc.params[i].second));
        }
        out.push_back('}');
    }
    out.append("}<|end_message|>");
    return out;
}

// ---------------------------------------------------------------------------
// Muse Glimmer template helpers (Harmony-style <|start|>/<|message|>/<|eot|>,
// recipients to=self/commentary/user/tool, <atem:function_calls> tool calls).
// ---------------------------------------------------------------------------

std::string replace_all_str(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string muse_esc(std::string_view value) {
    std::string s(value);
    s = replace_all_str(std::move(s), "<|", "< |");
    s = replace_all_str(std::move(s), "<image>", "< image>");
    s = replace_all_str(std::move(s), "<video>", "< video>");
    return s;
}

std::string muse_esc_header(std::string_view value) {
    std::string s = muse_esc(value);
    for (char& c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return s;
}

std::string muse_esc_attr(std::string_view value) {
    std::string s = muse_esc_header(value);
    s = replace_all_str(std::move(s), "&", "&amp;");
    s = replace_all_str(std::move(s), "\"", "&quot;");
    s = replace_all_str(std::move(s), "'", "&#39;");
    s = replace_all_str(std::move(s), "<", "&lt;");
    s = replace_all_str(std::move(s), ">", "&gt;");
    return s;
}

std::string muse_tojson(const JsonValue& val) {
    return json_tojson_value(val);
}

std::string muse_trim(std::string_view s) {
    return std::string(trim_ws(s));
}

bool muse_json_truthy(const JsonValue* v) {
    return json_is_truthy(v);
}

std::string muse_fn_line(const std::string& name, const JsonValue& fn, bool deferred) {
    const JsonValue* desc_v = fn.get("description");
    const std::string desc = (desc_v && desc_v->is_string()) ? std::get<std::string>(desc_v->v) : std::string();
    const JsonValue* p_v = fn.get("parameters");
    const bool p_present = p_v && p_v->is_object();
    if (deferred) {
        const std::string d = desc + " [deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + muse_esc(json_quote(name)) +
               ", \"description\": " + muse_esc(json_quote(d)) + ", \"defer_loading\": true}";
    }
    std::string p_str;
    if (!p_present || std::get<JsonObject>(p_v->v).empty()) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else {
        const auto& pobj = std::get<JsonObject>(p_v->v);
        p_str = muse_tojson(*p_v);
        if (pobj.find("additionalProperties") == pobj.end()) {
            if (!p_str.empty() && p_str.back() == '}') p_str.pop_back();
            p_str += ", \"additionalProperties\": false}";
        }
    }
    return "\n{\"name\": " + muse_esc(json_quote(name)) +
           ", \"description\": " + muse_esc(json_quote(desc)) +
           ", \"parameters\": " + muse_esc(p_str) + "}";
}

std::string muse_format_tool_defs(const std::vector<std::string>& tools_json) {
    std::string meta;
    std::string fns;
    bool loose = false;
    bool have_first_loose = false;
    std::string first_loose_name;
    std::vector<std::string> recipient_names;

    for (const std::string& tj : tools_json) {
        JsonValue root;
        JsonParser parser(tj, 32u);
        if (!parser.parse(root) || !root.is_object()) {
            fns += "\n" + tj;
            continue;
        }
        const std::string type = root.get("type") && root.get("type")->is_string()
                                     ? std::get<std::string>(root.get("type")->v)
                                     : std::string();
        if (type == "namespace") {
            const std::string ns_name = root.get("name") && root.get("name")->is_string()
                                            ? std::get<std::string>(root.get("name")->v)
                                            : std::string();
            const bool ns_deferred = muse_json_truthy(root.get("defer_loading"));
            std::string ns_desc = root.get("description") && root.get("description")->is_string()
                                      ? std::get<std::string>(root.get("description")->v)
                                      : std::string();
            if (ns_deferred) {
                ns_desc = ns_desc.empty()
                              ? std::string("[deferred: use tool_search to discover functions]")
                              : ns_desc + " [deferred: use tool_search to discover functions]";
            }
            meta += "\n{\"name\": " + muse_esc(json_quote(ns_name)) +
                    ", \"description\": " + muse_esc(json_quote(ns_desc)) +
                    (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
            recipient_names.push_back(ns_name + ".*");
            const JsonValue* members_v = root.get("tools");
            if (members_v && members_v->is_array()) {
                bool any_t = false;
                bool any_f = false;
                for (const JsonValue& m : std::get<JsonArray>(members_v->v)) {
                    const JsonValue* fn_obj = (m.get("function") && m.get("function")->is_object())
                                                  ? m.get("function") : &m;
                    const JsonValue* d = fn_obj->get("defer_loading");
                    if (!d) d = m.get("defer_loading");
                    if (d && d->is_bool() && !std::get<bool>(d->v)) any_f = true;
                    else any_t = true;
                }
                for (const JsonValue& m : std::get<JsonArray>(members_v->v)) {
                    const JsonValue* mfn = (m.get("function") && m.get("function")->is_object())
                                               ? m.get("function") : &m;
                    const std::string mname = mfn->get("name") && mfn->get("name")->is_string()
                                                  ? std::get<std::string>(mfn->get("name")->v)
                                                  : std::string();
                    const JsonValue* d = mfn->get("defer_loading");
                    if (!d) d = m.get("defer_loading");
                    const bool explicitly_false = d && d->is_bool() && !std::get<bool>(d->v);
                    const bool eager = any_t && any_f && explicitly_false;
                    const bool deferred = ns_deferred ? !eager : muse_json_truthy(d);
                    if (!ns_deferred || eager) {
                        fns += muse_fn_line(ns_name + "." + mname, *mfn, deferred);
                    }
                }
            }
        } else {
            const JsonValue* fn = (root.get("function") && root.get("function")->is_object())
                                      ? root.get("function") : &root;
            if (!loose) {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            const std::string fname = fn->get("name") && fn->get("name")->is_string()
                                          ? std::get<std::string>(fn->get("name")->v)
                                          : std::string();
            if (!have_first_loose) {
                have_first_loose = true;
                first_loose_name = fname;
                recipient_names.push_back("[func_name] (e.g., " + first_loose_name + ")");
            }
            const bool deferred = muse_json_truthy(fn->get("defer_loading"));
            fns += muse_fn_line(fname, *fn, deferred);
        }
    }

    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
    out += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n";
    out += "...\n</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
           "parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";
    out += "// Tool metadata" + meta + "\n// Function schemas" + fns;
    out += "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as "
           "its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather "
           "than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n";
    out += "that can span\n";
    out += "\"multiple\" lines\n";
    out += "</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
           "across separate messages in the same assistant turn, one per message.";
    return out;
}

std::string muse_format_valid_recipients(const std::vector<std::string>& tools_json) {
    std::vector<std::string> names;
    bool have_first = false;
    for (const std::string& tj : tools_json) {
        JsonValue root;
        JsonParser parser(tj, 32u);
        if (!parser.parse(root) || !root.is_object()) continue;
        const std::string type = root.get("type") && root.get("type")->is_string()
                                     ? std::get<std::string>(root.get("type")->v)
                                     : std::string();
        if (type == "namespace") {
            const std::string ns = root.get("name") && root.get("name")->is_string()
                                       ? std::get<std::string>(root.get("name")->v)
                                       : std::string();
            names.push_back(ns + ".*");
        } else {
            if (have_first) continue;
            const JsonValue* fn = (root.get("function") && root.get("function")->is_object())
                                      ? root.get("function") : &root;
            const std::string fn_name = fn->get("name") && fn->get("name")->is_string()
                                            ? std::get<std::string>(fn->get("name")->v)
                                            : std::string();
            have_first = true;
            names.push_back("[func_name] (e.g., " + fn_name + ")");
        }
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());

    std::string out = "Use the appropriate recipient for each message:\n\n";
    out += "- \"self\": private reasoning and tool planning.\n";
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
           "messages sent to the user before or between tool calls.\n";
    if (!tools_json.empty()) {
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question "
           "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";
    out += "# Valid recipients: \"self\", \"commentary\"";
    for (const std::string& n : names) {
        out += ", \"" + muse_esc_header(n) + "\"";
    }
    out += ", \"user\".";
    return out;
}

std::string muse_current_date() {
    std::time_t t = std::time(nullptr);
    std::tm tmv{};
#if defined(_WIN32)
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
                  tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday);
    return buf;
}

int muse_reasoning_strength(const std::string& effort) {
    if (effort == "low") return 8;
    if (effort == "medium") return 32;
    if (effort == "high") return 256;
    if (effort == "xhigh") return 512;
    return 512;
}

std::string muse_render_atem(const ToolCallItem& tc) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + muse_esc_attr(tc.name) + "\">\n";
    bool rendered = false;
    if (!tc.arguments_json.empty()) {
        JsonValue parsed;
        JsonParser ap(tc.arguments_json, 32u);
        if (ap.parse(parsed) && parsed.is_object()) {
            const auto& obj = std::get<JsonObject>(parsed.v);
            std::vector<std::string> keys;
            keys.reserve(obj.size());
            for (const auto& [k, _] : obj) keys.push_back(k);
            std::sort(keys.begin(), keys.end());
            for (const std::string& k : keys) {
                const JsonValue& v = obj.at(k);
                out += "<atem:parameter name=\"" + muse_esc_attr(k) + "\">";
                if (v.is_bool()) {
                    out += std::get<bool>(v.v) ? "true" : "false";
                } else if (v.is_null()) {
                    out += "null";
                } else if (v.is_string()) {
                    out += muse_esc(std::get<std::string>(v.v));
                } else if (v.is_array() || v.is_object()) {
                    out += muse_esc(muse_tojson(v));
                } else {
                    out += json_compact_value(v);
                }
                out += "</atem:parameter>\n";
            }
            rendered = true;
        }
    }
    if (!rendered) {
        for (const auto& [k, val] : tc.params) {
            out += "<atem:parameter name=\"" + muse_esc_attr(k) + "\">" + muse_esc(val) +
                   "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

} // namespace

ChatTemplateKind detect_chat_template_kind(std::string_view template_hint) {
    if (template_hint.find("<|message_user|>") != std::string_view::npos &&
        template_hint.find("<|content_text|>") != std::string_view::npos) {
        return ChatTemplateKind::Inkling2;
    }
    if (template_hint.find("<zyphra_tool_call>") != std::string_view::npos ||
        template_hint.find("enable_thinking == 'hybrid'") != std::string_view::npos) {
        return ChatTemplateKind::Zaya;
    }
    if (template_hint.find("<|tool_call_start|>") != std::string_view::npos) {
        return ChatTemplateKind::Lfm2;
    }
    if (template_hint.find("<tool_call>\\n<function=") != std::string_view::npos &&
        template_hint.find("<parameter=") != std::string_view::npos &&
        template_hint.find("render_tool_calls") != std::string_view::npos) {
        return ChatTemplateKind::Lfm3;
    }
    if (template_hint.find("render_extra_keys") != std::string_view::npos &&
        template_hint.find("truncate_history_thinking") != std::string_view::npos &&
        template_hint.find("<parameter=") != std::string_view::npos) {
        return ChatTemplateKind::Dory2;
    }
    if (template_hint.find("<atem:function_calls>") != std::string_view::npos &&
        template_hint.find("render_valid_recipients") != std::string_view::npos) {
        return ChatTemplateKind::Muse;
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

    if (kind == ChatTemplateKind::Inkling2) {
        std::string out;
        if (!opts.tools_json.empty()) {
            out.append(format_inkling2_tool_declare(opts.tools_json));
        }
        auto emit_effort = [&]() {
            out.append("<|message_system|><|content_text|>Thinking effort level: ");
            out.append(opts.enable_thinking == 0 ? "0" : "0.9");
            out.append("<|end_message|>");
        };
        bool effort_emitted = false;
        for (size_t mi = 0; mi < messages.size(); ++mi) {
            const ChatMessage& m = messages[mi];
            const std::string role = normalize_role(m.role);
            if (!effort_emitted && role != "system") {
                emit_effort();
                effort_emitted = true;
            }
            std::string header = "<|message_user|>";
            if (role == "system") header = "<|message_system|>";
            else if (role == "assistant") header = "<|message_model|>";
            else if (role == "tool") {
                header = "<|message_tool|>";
                std::string tname = m.tool_name;
                if (tname.empty() && !m.tool_call_id.empty()) {
                    for (size_t pi = 0; pi < mi; ++pi) {
                        if (normalize_role(messages[pi].role) != "assistant") continue;
                        for (const ToolCallItem& tc : messages[pi].tool_calls) {
                            if (tc.call_id == m.tool_call_id && !tc.name.empty()) {
                                tname = tc.name;
                                break;
                            }
                        }
                    }
                }
                header.append(tname);
            }
            if (role == "assistant" && !m.reasoning_content.empty()) {
                out.append(header);
                out.append("<|content_thinking|>");
                out.append(m.reasoning_content);
                out.append("<|end_message|>");
            }
            if (!m.content.empty() ||
                !(role == "assistant" && (!m.tool_calls.empty() || !m.reasoning_content.empty()))) {
                out.append(header);
                out.append("<|content_text|>");
                out.append(m.content);
                out.append("<|end_message|>");
            }
            if (role == "assistant") {
                for (const ToolCallItem& tc : m.tool_calls) {
                    out.append(format_inkling2_tool_call(tc));
                }
                out.append("<|content_model_end_sampling|>");
            }
        }
        if (!effort_emitted) emit_effort();
        return out;
    }

    if (kind == ChatTemplateKind::Zaya) {
        std::string out;
        if (!opts.bos_token.empty()) out.append(opts.bos_token);

        const bool first_is_sys = !messages.empty() && (normalize_role(messages[0].role) == "system");
        const std::string_view sys_msg = first_is_sys ? std::string_view(messages[0].content) : std::string_view{};
        out.append("<|im_start|>system\n");
        out.append(sys_msg);
        if (!opts.tools_json.empty()) {
            if (!sys_msg.empty()) out.append("\n\n");
            out.append(format_zaya_tool_definitions(opts.tools_json));
        }
        out.append("<|im_end|>\n");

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
                std::string content;
                if (!trim_ws(messages[i].reasoning_content).empty()) {
                    std::string reasoning = strip_one_edge_newline(messages[i].reasoning_content);
                    std::string_view answer = raw_content;
                    if (answer.size() >= 2 && answer[0] == '\n' && answer[1] == '\n') answer.remove_prefix(2);
                    content = "<think>\n" + reasoning + "\n</think>\n\n" + std::string(answer);
                } else if (raw_content.find("<think>") == std::string::npos &&
                           raw_content.find("</think>") == std::string::npos) {
                    std::string_view answer = raw_content;
                    if (answer.size() >= 2 && answer[0] == '\n' && answer[1] == '\n') answer.remove_prefix(2);
                    content = "<think></think>\n\n" + std::string(answer);
                } else {
                    content = raw_content;
                }
                if (!messages[i].tool_calls.empty()) {
                    const std::string_view trimmed = trim_ws(content);
                    if (!trimmed.empty()) {
                        out.append(trimmed);
                        out.append("\n\n");
                    } else {
                        out.append("<think></think>\n\n");
                    }
                    for (const auto& tc : messages[i].tool_calls) {
                        out.append("<zyphra_tool_call>\n<function=");
                        out.append(tc.name);
                        out.append(">\n");
                        if (!tc.params.empty()) {
                            for (const auto& kv : tc.params) {
                                out.append("<parameter=");
                                out.append(kv.first);
                                out.append(">\n");
                                out.append(kv.second);
                                out.append("\n</parameter>\n");
                            }
                        } else if (!tc.arguments_json.empty()) {
                            JsonValue parsed;
                            JsonParser ap(tc.arguments_json, 32u);
                            if (ap.parse(parsed) && parsed.is_object()) {
                                const auto& obj = std::get<JsonObject>(parsed.v);
                                std::vector<std::string> keys;
                                keys.reserve(obj.size());
                                for (const auto& [k, _] : obj) keys.push_back(k);
                                std::sort(keys.begin(), keys.end());
                                for (const std::string& k : keys) {
                                    const JsonValue& v = obj.at(k);
                                    out.append("<parameter=");
                                    out.append(k);
                                    out.append(">\n");
                                    if (v.is_string()) {
                                        out.append(std::get<std::string>(v.v));
                                    } else {
                                        out.append(json_compact_value(v));
                                    }
                                    out.append("\n</parameter>\n");
                                }
                            } else {
                                out.append("<parameter=arguments>\n");
                                out.append(tc.arguments_json);
                                out.append("\n</parameter>\n");
                            }
                        }
                        out.append("</function>\n</zyphra_tool_call>\n");
                    }
                    out.append("<|im_end|>\n");
                } else {
                    out.append(trim_ws(content));
                    out.append("<|im_end|>\n");
                }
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
                out.append("<think></think>\n\n");
            } else if (opts.enable_thinking == 1) {
                out.append("<think>\n");
            } else {
                out.append("<think>");
            }
        }
        return out;
    }

    if (kind == ChatTemplateKind::Lfm2) {
        std::string out;
        if (!opts.bos_token.empty()) out.append(opts.bos_token);

        const bool first_is_sys = !messages.empty() && (normalize_role(messages[0].role) == "system");
        std::string sys_prompt = first_is_sys ? messages[0].content : std::string();
        if (!opts.tools_json.empty()) {
            if (!sys_prompt.empty()) sys_prompt.push_back('\n');
            sys_prompt.append("List of tools: [");
            for (size_t i = 0; i < opts.tools_json.size(); ++i) {
                if (i > 0) sys_prompt.append(", ");
                sys_prompt.append(opts.tools_json[i]);
            }
            sys_prompt.push_back(']');
        }
        if (!sys_prompt.empty()) {
            out.append("<|im_start|>system\n");
            out.append(sys_prompt);
            out.append("<|im_end|>\n");
        }

        for (size_t i = 0; i < messages.size(); ++i) {
            const std::string role = normalize_role(messages[i].role);
            if (i == 0 && role == "system") continue;
            out.append("<|im_start|>");
            out.append(role);
            out.push_back('\n');
            if (role == "assistant") {
                if (!messages[i].reasoning_content.empty()) {
                    out.append("<think>");
                    out.append(messages[i].reasoning_content);
                    out.append("</think>");
                }
                out.append(messages[i].content);
                if (!messages[i].tool_calls.empty()) {
                    out.append(format_lfm2_tool_calls(messages[i].tool_calls));
                }
            } else {
                out.append(messages[i].content);
            }
            out.append("<|im_end|>\n");
        }

        if (opts.add_generation_prompt) {
            out.append("<|im_start|>assistant\n");
            if (opts.enable_thinking == 1) {
                out.append("<think>\n");
            }
        }
        return out;
    }

    if (kind == ChatTemplateKind::Lfm3) {
        std::string out;
        if (!opts.bos_token.empty()) out.append(opts.bos_token);

        const bool first_is_sys = !messages.empty() && (normalize_role(messages[0].role) == "system");
        std::string sys_prompt = first_is_sys ? messages[0].content : std::string();
        if (!opts.tools_json.empty()) {
            std::string tool_lines;
            for (const std::string& tj : opts.tools_json) {
                bool skip = false;
                const std::string formatted = format_lfm3_tool_json(tj, skip);
                if (skip) continue;
                if (!tool_lines.empty()) tool_lines.push_back('\n');
                tool_lines.append(formatted);
            }
            if (!tool_lines.empty()) {
                if (!sys_prompt.empty()) sys_prompt.append("\n\n");
                sys_prompt.append("<tools>\n");
                sys_prompt.append(tool_lines);
                sys_prompt.append("\n</tools>");
            }
        }
        if (!sys_prompt.empty()) {
            out.append("<|im_start|>system\n");
            out.append(sys_prompt);
            out.append("<|im_end|>\n");
        }

        const size_t start_idx = first_is_sys ? 1 : 0;
        int64_t last_user_idx = -1;
        for (size_t i = start_idx; i < messages.size(); ++i) {
            if (normalize_role(messages[i].role) == "user") {
                last_user_idx = static_cast<int64_t>(i);
            }
        }
        const bool think_enabled = (opts.enable_thinking == 1) ||
                                   (opts.enable_thinking == -1 && lfm3_default_enable_thinking(opts.template_hint));

        for (size_t i = start_idx; i < messages.size(); ++i) {
            const std::string role = normalize_role(messages[i].role);
            out.append("<|im_start|>");
            out.append(role);
            out.push_back('\n');
            if (role == "assistant") {
                const bool keep_thinking = static_cast<int64_t>(i) > last_user_idx;
                std::string content = messages[i].content;
                if (!keep_thinking) {
                    const size_t close_pos = content.find("</think>");
                    if (close_pos != std::string::npos) {
                        content = std::string(trim_ws(std::string_view(content).substr(close_pos + 8)));
                    }
                    content = "<think></think>" + content;
                } else if (!messages[i].reasoning_content.empty()) {
                    content = "<think>" + messages[i].reasoning_content + "</think>" + content;
                } else if (content.find("</think>") == std::string::npos) {
                    content = "<think></think>" + content;
                }
                if (!think_enabled && content.compare(0, 15, "<think></think>") == 0) {
                    out.append("<think></think>");
                    out.append(content.substr(15));
                } else {
                    out.append(content);
                }
                if (!messages[i].tool_calls.empty()) {
                    out.append(format_lfm3_tool_calls(messages[i].tool_calls));
                }
                out.append("<|im_end|>\n");
            } else if (role == "tool") {
                if (messages[i].content.find("<tool_response>") != std::string::npos) {
                    out.append(messages[i].content);
                } else {
                    out.append("<tool_response>\n");
                    out.append(messages[i].content);
                    out.append("\n</tool_response>");
                }
                out.append("<|im_end|>\n");
            } else {
                out.append(messages[i].content);
                out.append("<|im_end|>\n");
            }
        }

        if (opts.add_generation_prompt) {
            out.append("<|im_start|>assistant\n");
            if (think_enabled) {
                out.append("<think>");
            } else {
                out.append("<think></think>");
            }
        }
        return out;
    }

    if (kind == ChatTemplateKind::Dory2) {
        std::string out;
        if (!opts.bos_token.empty()) out.append(opts.bos_token);

        const bool first_is_sys = !messages.empty() && (normalize_role(messages[0].role) == "system");
        std::string sys_prompt = first_is_sys ? messages[0].content : std::string();
        out.append("<|im_start|>system\n");
        out.append(sys_prompt);
        if (!opts.tools_json.empty()) {
            if (!sys_prompt.empty()) out.append("\n\n");
            out.append(format_dory2_tools_block(opts.tools_json));
        }
        out.append("<|im_end|>\n");

        const size_t start_idx = first_is_sys ? 1 : 0;
        int64_t last_user_idx = -1;
        for (size_t i = start_idx; i < messages.size(); ++i) {
            if (normalize_role(messages[i].role) == "user") {
                last_user_idx = static_cast<int64_t>(i);
            }
        }
        const bool think_enabled = (opts.enable_thinking != 0);

        for (size_t i = start_idx; i < messages.size(); ++i) {
            const std::string role = normalize_role(messages[i].role);
            if (role == "assistant") {
                std::string content;
                if (!trim_ws(messages[i].reasoning_content).empty()) {
                    content = "<think>\n" + messages[i].reasoning_content + "</think>" + messages[i].content;
                } else {
                    content = messages[i].content;
                    if (content.find("<think>") == std::string::npos &&
                        content.find("</think>") == std::string::npos) {
                        content = "<think></think>" + content;
                    }
                }
                const bool keep_thinking = !(static_cast<int64_t>(i) < last_user_idx);
                if (!messages[i].tool_calls.empty()) {
                    out.append("<|im_start|>assistant\n");
                    if (!trim_ws(content).empty()) {
                        if (keep_thinking) {
                            out.append(trim_ws(content));
                            out.push_back('\n');
                        } else {
                            std::string c = content;
                            if (const size_t close_pos = c.find("</think>"); close_pos != std::string::npos) {
                                c = c.substr(close_pos + 8);
                            } else if (const size_t open_pos = c.find("<think>"); open_pos != std::string::npos) {
                                c = c.substr(0, open_pos);
                            }
                            out.append("<think></think>");
                            out.append(c);
                            out.push_back('\n');
                        }
                    } else {
                        out.append("<think></think>");
                    }
                    out.append(format_dory2_tool_calls(messages[i].tool_calls));
                    out.append("<|im_end|>\n");
                } else if (keep_thinking) {
                    out.append("<|im_start|>assistant\n");
                    out.append(trim_ws(content));
                    out.append("<|im_end|>\n");
                } else {
                    std::string c = content;
                    if (c.find("<think>") != std::string::npos && c.find("</think>") != std::string::npos) {
                        const size_t close_pos = c.rfind("</think>");
                        c = "<think></think>" + c.substr(close_pos + 8);
                    }
                    const std::string_view ct = trim_ws(c);
                    out.append("<|im_start|>assistant\n");
                    if (!ct.empty()) out.append(ct);
                    out.append("<|im_end|>\n");
                }
            } else if (role == "tool") {
                const bool prev_is_tool = (i > start_idx) && (normalize_role(messages[i - 1].role) == "tool");
                const bool next_is_tool = (i + 1 < messages.size()) && (normalize_role(messages[i + 1].role) == "tool");
                if (!prev_is_tool) out.append("<|im_start|>user\n");
                out.append("<tool_response>\n");
                out.append(messages[i].content);
                out.append("\n</tool_response>\n");
                if (!next_is_tool) out.append("<|im_end|>\n");
            } else {
                out.append("<|im_start|>");
                out.append(role);
                out.push_back('\n');
                out.append(messages[i].content);
                out.append("<|im_end|>\n");
            }
        }

        if (opts.add_generation_prompt) {
            out.append(think_enabled ? "<|im_start|>assistant\n<think>\n"
                                     : "<|im_start|>assistant\n<think></think>");
        }
        return out;
    }

    if (kind == ChatTemplateKind::Muse) {
        std::string out;
        if (!opts.bos_token.empty()) out.append(opts.bos_token);

        bool has_first_instr = !messages.empty() &&
                               (messages[0].role == "system" || messages[0].role == "developer");
        std::string instructions;
        size_t start_idx = 0;
        if (has_first_instr) {
            instructions = muse_esc(messages[0].content);
            instructions = replace_all_str(std::move(instructions), "Reasoning effort", "Reasoning strength");
            instructions = replace_all_str(std::move(instructions), "Reasoning Effort", "Reasoning Strength");
            instructions = replace_all_str(std::move(instructions), "reasoning effort", "reasoning strength");
            instructions = replace_all_str(std::move(instructions), "REASONING EFFORT", "REASONING STRENGTH");
            start_idx = 1;
        }

        const std::string cutoff = opts.cutoff_date.empty() ? std::string("2026-02-28") : opts.cutoff_date;
        const std::string cur_date = opts.current_date.empty() ? muse_current_date() : opts.current_date;
        std::vector<std::string> parts;
        parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
        parts.push_back("Knowledge cutoff: " + cutoff + ".");
        if (!cur_date.empty()) parts.push_back("Current date: " + cur_date + ".");
        if (!instructions.empty()) parts.push_back(instructions);
        if (!opts.tools_json.empty()) {
            parts.push_back(muse_trim(muse_format_tool_defs(opts.tools_json)));
        }
        std::string instr_lower = instructions;
        for (char& c : instr_lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (instr_lower.find("reasoning strength:") == std::string::npos) {
            const std::string effort = opts.reasoning_effort.empty() ? std::string("xhigh") : opts.reasoning_effort;
            parts.push_back("Reasoning strength: " + std::to_string(muse_reasoning_strength(effort)) + ".");
        }
        parts.push_back(muse_trim(muse_format_valid_recipients(opts.tools_json)));

        out.append("<|start|>system<|message|>");
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            if (pi > 0) out.append("\n\n");
            out.append(parts[pi]);
        }
        out.append("<|eot|>");

        for (size_t i = start_idx; i < messages.size(); ++i) {
            const ChatMessage& m = messages[i];
            const std::string& role = m.role;
            const bool same_next_role =
                (i + 1 < messages.size()) && (messages[i + 1].role == role);
            const std::string end_token = same_next_role ? "<|eom|>" : "<|eot|>";
            if (role == "system" || role == "developer") {
                out.append("<|start|>");
                out.append(role);
                out.append("<|message|>");
                out.append(muse_esc(m.content));
                out.append("<|eot|>");
            } else if (role == "user") {
                out.append("<|start|>user<|message|>");
                out.append(muse_esc(m.content));
                out.append("<|eot|>");
            } else if (role == "tool") {
                std::string tname = m.tool_name;
                if (tname.empty() && !m.tool_call_id.empty()) {
                    for (size_t pi = 0; pi < i; ++pi) {
                        if (messages[pi].role != "assistant") continue;
                        bool found = false;
                        for (const ToolCallItem& tc : messages[pi].tool_calls) {
                            if (tc.call_id == m.tool_call_id && !tc.name.empty()) {
                                tname = tc.name;
                                found = true;
                                break;
                            }
                        }
                        if (found) break;
                    }
                    if (tname.empty()) tname = m.tool_call_id;
                }
                if (tname.empty()) tname = "tool";
                out.append("<|start|>tool ");
                out.append(muse_esc_header(tname));
                out.append("<|message|><tool_output name=\"");
                out.append(muse_esc_attr(tname));
                out.append("\">\n");
                out.append(muse_esc(m.content));
                out.append("\n</tool_output><|eot|>");
            } else if (role == "assistant") {
                const std::string& reasoning = m.reasoning_content;
                if (!reasoning.empty()) {
                    out.append("<|start|>assistant to=self<|message|>");
                    out.append(muse_esc(reasoning));
                    out.append("<|eom|>");
                }
                const std::string body = muse_esc(m.content);
                if (!m.tool_calls.empty()) {
                    if (!body.empty()) {
                        out.append("<|start|>assistant to=commentary<|message|>");
                        out.append(body);
                        out.append("<|eom|>");
                    }
                    for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                        out.append("<|start|>assistant to=");
                        out.append(muse_esc_header(m.tool_calls[ti].name));
                        out.append("<|message|>");
                        out.append(muse_render_atem(m.tool_calls[ti]));
                        out.append((ti + 1 == m.tool_calls.size()) ? end_token : "<|eom|>");
                    }
                } else if (!body.empty() || reasoning.empty()) {
                    const std::string recipient = m.recipient.empty() ? std::string("user") : m.recipient;
                    const bool end_turn = (recipient == "user");
                    out.append("<|start|>assistant to=");
                    out.append(muse_esc_header(recipient));
                    out.append("<|message|>");
                    out.append(body);
                    out.append(end_turn ? "<|eot|>" : "<|eom|>");
                }
            }
        }
        if (opts.add_generation_prompt) {
            out.append("<|start|>assistant");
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
        if (!fn_attrs.empty() && fn_attrs[0] == '=') {
            item.name = extract_eq_tag_name(fn_attrs.substr(1));
        } else {
            item.name = extract_attr_value(fn_attrs, "name");
        }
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
            const bool eq_syntax = !pattrs.empty() && pattrs[0] == '=';
            const std::string pname = eq_syntax ? extract_eq_tag_name(pattrs.substr(1))
                                                : extract_attr_value(pattrs, "name");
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
                item.params.emplace_back(pname, eq_syntax ? strip_one_edge_newline(raw_val)
                                                          : extract_param_value(raw_val));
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

size_t parse_lfm2_tool_calls(std::string_view text,
                             const std::vector<std::string>& tools_json,
                             std::string& cleaned_text,
                             std::vector<ToolCallItem>& out_calls) {
    cleaned_text.clear();
    out_calls.clear();
    constexpr std::string_view kOpen = "<|tool_call_start|>";
    constexpr std::string_view kClose = "<|tool_call_end|>";
    const ToolSchemaMap schemas = build_tool_schemas(tools_json);

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t os = text.find(kOpen, pos);
        if (os == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }
        const size_t body_start = os + kOpen.size();
        const size_t ce = text.find(kClose, body_start);
        if (ce == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }
        const std::string_view body = text.substr(body_start, ce - body_start);
        const size_t prev_count = out_calls.size();
        if (parse_lfm2_call_list(body, schemas, out_calls) && out_calls.size() > prev_count) {
            cleaned_text.append(text.substr(pos, os - pos));
            pos = ce + kClose.size();
        } else {
            const size_t next_pos = ce + kClose.size();
            cleaned_text.append(text.substr(pos, next_pos - pos));
            pos = next_pos;
        }
    }
    return out_calls.size();
}

size_t parse_lfm2_tool_calls(std::string_view text,
                             std::string& cleaned_text,
                             std::vector<ToolCallItem>& out_calls) {
    static const std::vector<std::string> kNoTools;
    return parse_lfm2_tool_calls(text, kNoTools, cleaned_text, out_calls);
}

size_t parse_inkling2_tool_calls(std::string_view text,
                                 const std::vector<std::string>& tools_json,
                                 std::string& cleaned_text,
                                 std::vector<ToolCallItem>& out_calls) {
    cleaned_text.clear();
    out_calls.clear();
    constexpr std::string_view kMsgModel = "<|message_model|>";
    constexpr std::string_view kInvoke = "<|content_invoke_tool_json|>";
    constexpr std::string_view kEndMsg = "<|end_message|>";
    constexpr std::string_view kEndSamp = "<|content_model_end_sampling|>";
    const ToolSchemaMap schemas = build_tool_schemas(tools_json);

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t inv = text.find(kInvoke, pos);
        if (inv == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }
        const size_t body_start = inv + kInvoke.size();
        const size_t end_m = text.find(kEndMsg, body_start);
        if (end_m == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }

        // Trim optional preceding <|message_model|>NAME header.
        size_t span_start = inv;
        std::string hdr_name;
        const size_t hdr = text.rfind(kMsgModel, inv);
        if (hdr != std::string_view::npos && hdr >= pos &&
            text.find(kEndMsg, hdr) == end_m) {
            span_start = hdr;
            hdr_name = std::string(trim_ws(text.substr(hdr + kMsgModel.size(), inv - (hdr + kMsgModel.size()))));
        }

        const std::string_view body = trim_ws(text.substr(body_start, end_m - body_start));
        JsonValue parsed;
        JsonParser jp(body, 32u);
        if (!jp.parse(parsed) || !parsed.is_object()) {
            const size_t next_pos = end_m + kEndMsg.size();
            cleaned_text.append(text.substr(pos, next_pos - pos));
            pos = next_pos;
            continue;
        }

        std::string name = hdr_name;
        if (const JsonValue* nv = parsed.get("name"); nv && nv->is_string() &&
            !std::get<std::string>(nv->v).empty()) {
            name = std::get<std::string>(nv->v);
        }
        if (name.empty()) {
            const size_t next_pos = end_m + kEndMsg.size();
            cleaned_text.append(text.substr(pos, next_pos - pos));
            pos = next_pos;
            continue;
        }

        const JsonValue* av = parsed.get("args");
        if (!av) av = parsed.get("arguments");

        ToolCallItem item;
        item.call_id = make_call_id();
        item.name = name;
        const ParamSchemaMap* pschema = nullptr;
        if (auto sit = schemas.find(item.name); sit != schemas.end()) pschema = &sit->second;

        if (av && av->is_object()) {
            const auto& obj = std::get<JsonObject>(av->v);
            std::vector<std::string> keys;
            keys.reserve(obj.size());
            for (const auto& [k, _] : obj) keys.push_back(k);
            std::sort(keys.begin(), keys.end());
            std::string args = "{";
            for (size_t ki = 0; ki < keys.size(); ++ki) {
                if (ki > 0) args.push_back(',');
                const std::string& k = keys[ki];
                const JsonValue& v = obj.at(k);
                args.append(json_quote(k));
                args.push_back(':');
                std::string vj = json_compact_value(v);
                std::string vr = v.is_string() ? std::get<std::string>(v.v) : vj;
                if (v.is_string() && pschema) {
                    if (auto pit = pschema->find(k); pit != pschema->end()) {
                        const uint32_t tm = pit->second;
                        if ((tm & kTyString) == 0u && tm != 0u) vj = format_param_json_value(vr, tm);
                    }
                }
                args.append(vj);
                item.params.emplace_back(k, std::move(vr));
            }
            args.push_back('}');
            item.arguments_json = std::move(args);
        } else if (av && av->is_string()) {
            item.arguments_json = std::get<std::string>(av->v);
        } else {
            item.arguments_json = "{}";
        }

        cleaned_text.append(text.substr(pos, span_start - pos));
        out_calls.push_back(std::move(item));
        pos = end_m + kEndMsg.size();
    }

    if (!out_calls.empty()) {
        for (std::string_view tok : {kMsgModel, std::string_view("<|content_text|>"), kEndMsg, kEndSamp}) {
            size_t p = 0;
            while ((p = cleaned_text.find(tok, p)) != std::string::npos) {
                cleaned_text.erase(p, tok.size());
            }
        }
    }
    return out_calls.size();
}

size_t parse_inkling2_tool_calls(std::string_view text,
                                 std::string& cleaned_text,
                                 std::vector<ToolCallItem>& out_calls) {
    static const std::vector<std::string> kNoTools;
    return parse_inkling2_tool_calls(text, kNoTools, cleaned_text, out_calls);
}

size_t parse_muse_tool_calls(std::string_view text,
                             const std::vector<std::string>& tools_json,
                             std::string& cleaned_text,
                             std::vector<ToolCallItem>& out_calls) {
    cleaned_text.clear();
    out_calls.clear();
    constexpr std::string_view kBlockOpen = "<atem:function_calls>";
    constexpr std::string_view kBlockClose = "</atem:function_calls>";
    constexpr std::string_view kInvokeOpen = "<atem:invoke";
    constexpr std::string_view kInvokeClose = "</atem:invoke>";
    constexpr std::string_view kParamOpen = "<atem:parameter";
    constexpr std::string_view kParamClose = "</atem:parameter>";
    const ToolSchemaMap schemas = build_tool_schemas(tools_json);

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t os = text.find(kBlockOpen, pos);
        if (os == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }
        const size_t ce = text.find(kBlockClose, os + kBlockOpen.size());
        if (ce == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }
        const std::string_view block = text.substr(os + kBlockOpen.size(),
                                                   ce - (os + kBlockOpen.size()));
        std::vector<ToolCallItem> calls;
        size_t ip = 0;
        while (ip < block.size()) {
            const size_t io = block.find(kInvokeOpen, ip);
            if (io == std::string_view::npos) break;
            const size_t tag_end = block.find('>', io + kInvokeOpen.size());
            if (tag_end == std::string_view::npos) break;
            const std::string_view attrs = block.substr(io + kInvokeOpen.size(),
                                                        tag_end - (io + kInvokeOpen.size()));
            const std::string name = extract_attr_value(attrs, "name");
            const size_t ic = block.find(kInvokeClose, tag_end + 1);
            if (ic == std::string_view::npos) break;
            if (name.empty()) {
                ip = ic + kInvokeClose.size();
                continue;
            }
            const std::string_view body = block.substr(tag_end + 1, ic - (tag_end + 1));
            ToolCallItem item;
            item.call_id = make_call_id();
            item.name = name;
            size_t pp = 0;
            while (pp < body.size()) {
                const size_t po = body.find(kParamOpen, pp);
                if (po == std::string_view::npos) break;
                const size_t ptag_end = body.find('>', po + kParamOpen.size());
                if (ptag_end == std::string_view::npos) break;
                const std::string_view pattrs = body.substr(po + kParamOpen.size(),
                                                            ptag_end - (po + kParamOpen.size()));
                const std::string pname = extract_attr_value(pattrs, "name");
                const size_t pc = body.find(kParamClose, ptag_end + 1);
                if (pc == std::string_view::npos) break;
                if (!pname.empty()) {
                    const std::string_view raw_val = body.substr(ptag_end + 1,
                                                                 pc - (ptag_end + 1));
                    item.params.emplace_back(pname, std::string(raw_val));
                }
                pp = pc + kParamClose.size();
            }
            const ParamSchemaMap* pschema = nullptr;
            if (auto sit = schemas.find(item.name); sit != schemas.end()) pschema = &sit->second;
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
            calls.push_back(std::move(item));
            ip = ic + kInvokeClose.size();
        }
        if (calls.empty()) {
            const size_t next_pos = ce + kBlockClose.size();
            cleaned_text.append(text.substr(pos, next_pos - pos));
            pos = next_pos;
            continue;
        }
        cleaned_text.append(text.substr(pos, os - pos));
        for (ToolCallItem& c : calls) out_calls.push_back(std::move(c));
        pos = ce + kBlockClose.size();
    }
    return out_calls.size();
}

size_t parse_muse_tool_calls(std::string_view text,
                             std::string& cleaned_text,
                             std::vector<ToolCallItem>& out_calls) {
    static const std::vector<std::string> kNoTools;
    return parse_muse_tool_calls(text, kNoTools, cleaned_text, out_calls);
}

} // namespace loom
