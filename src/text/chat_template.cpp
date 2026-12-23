#include "loom/chat_template.hpp"
#include "loom/json_writer.hpp"

#include <algorithm>
#include <atomic>

namespace loom {

namespace {

std::atomic<uint64_t> g_call_seq{1};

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
            out.append("<![CDATA[");
            out.append(v);
            out.append("]]>");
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

std::string extract_attr_value(std::string_view tag_attrs, std::string_view attr_name) {
    std::string needle(attr_name);
    needle.append("=\"");
    const size_t pos = tag_attrs.find(needle);
    if (pos == std::string_view::npos) return {};
    const size_t start = pos + needle.size();
    const size_t end = tag_attrs.find('"', start);
    if (end == std::string_view::npos) return {};
    return std::string(tag_attrs.substr(start, end - start));
}

std::string make_call_id() {
    const uint64_t id = g_call_seq.fetch_add(1, std::memory_order_relaxed);
    return "call_" + std::to_string(id);
}

} // namespace

ChatTemplateKind detect_chat_template_kind(std::string_view template_hint) {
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
                            std::string& cleaned_text,
                            std::vector<ToolCallItem>& out_calls) {
    cleaned_text.clear();
    out_calls.clear();
    constexpr std::string_view kOpenFn = "<function ";
    constexpr std::string_view kCloseFn = "</function>";
    constexpr std::string_view kOpenParam = "<param ";
    constexpr std::string_view kCloseParam = "</param>";
    constexpr std::string_view kCdataStart = "<![CDATA[";
    constexpr std::string_view kCdataEnd = "]]>";

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t fn_start = text.find(kOpenFn, pos);
        if (fn_start == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }
        const size_t tag_end = text.find('>', fn_start + kOpenFn.size());
        const size_t fn_end = (tag_end != std::string_view::npos) ? text.find(kCloseFn, tag_end + 1) : std::string_view::npos;
        if (tag_end == std::string_view::npos || fn_end == std::string_view::npos) {
            cleaned_text.append(text.substr(pos));
            break;
        }
        cleaned_text.append(text.substr(pos, fn_start - pos));
        const std::string_view fn_attrs = text.substr(fn_start + kOpenFn.size(), tag_end - (fn_start + kOpenFn.size()));
        const std::string_view body = text.substr(tag_end + 1, fn_end - (tag_end + 1));

        ToolCallItem item;
        item.call_id = make_call_id();
        item.name = extract_attr_value(fn_attrs, "name");

        size_t ppos = 0;
        while (ppos < body.size()) {
            const size_t ps = body.find(kOpenParam, ppos);
            if (ps == std::string_view::npos) break;
            const size_t pt = body.find('>', ps + kOpenParam.size());
            if (pt == std::string_view::npos) break;
            const std::string_view pattrs = body.substr(ps + kOpenParam.size(), pt - (ps + kOpenParam.size()));
            const std::string pname = extract_attr_value(pattrs, "name");
            const size_t val_start = pt + 1;
            const size_t pe = body.find(kCloseParam, val_start);
            if (pe == std::string_view::npos) break;
            std::string_view raw_val = body.substr(val_start, pe - val_start);
            if (raw_val.size() >= kCdataStart.size() + kCdataEnd.size() &&
                raw_val.substr(0, kCdataStart.size()) == kCdataStart &&
                raw_val.substr(raw_val.size() - kCdataEnd.size()) == kCdataEnd) {
                raw_val = raw_val.substr(kCdataStart.size(), raw_val.size() - kCdataStart.size() - kCdataEnd.size());
            }
            item.params.emplace_back(pname, std::string(raw_val));
            ppos = pe + kCloseParam.size();
        }
        // Build compact JSON arguments object.
        std::string args = "{";
        for (size_t i = 0; i < item.params.size(); ++i) {
            if (i > 0) args.push_back(',');
            args.append(json_quote(item.params[i].first));
            args.push_back(':');
            args.append(json_quote(item.params[i].second));
        }
        args.push_back('}');
        item.arguments_json = std::move(args);

        if (!item.name.empty()) {
            out_calls.push_back(std::move(item));
        }
        pos = fn_end + kCloseFn.size();
    }
    return out_calls.size();
}

} // namespace loom
