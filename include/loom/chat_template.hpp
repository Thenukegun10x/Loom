#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace loom {

struct ToolCallItem {
    std::string call_id;
    std::string name;
    // Parameter key/value pairs formatted for MiniCPM5 XML template rendering.
    std::vector<std::pair<std::string, std::string>> params;
    // Raw JSON arguments string (used in /v1/responses output items).
    std::string arguments_json;
};

struct ChatMessage {
    std::string role;               // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;
    std::vector<ToolCallItem> tool_calls;
    std::string tool_call_id = {};
    std::string tool_name = {};
    std::string recipient = {};     // Muse: assistant recipient (default "user")
};

enum class ChatTemplateKind : uint8_t {
    Auto = 0,
    ChatML = 1,   // <|im_start|>role\ncontent<|im_end|>\n (MiniCPM5, Qwen2/3, etc.)
    Plain = 2,    // role: content\n
    Zaya = 3,     // ChatML + always-present system turn, hybrid thinking, zyphra tool tags
    Inkling2 = 4, // <|message_system|><|content_text|>Thinking effort level: ...<|end_message|>
    Lfm2 = 5,     // ChatML + List of tools + <|tool_call_start|>[fn(k='v')]<|tool_call_end|>
    Lfm3 = 6,     // ChatML + <tools> JSON lines + <tool_call><function=fn><parameter=k>...</parameter></function></tool_call>
    Dory2 = 7,    // ChatML + always-present system turn + XML <tools><function><name>... + <think>\n default
    Muse = 8,     // <|start|>role[ to=recipient]<|message|>...<|eot|>/<|eom|> + <atem:function_calls>
};

struct ChatRenderOptions {
    ChatTemplateKind kind = ChatTemplateKind::Auto;
    std::string_view template_hint;          // Raw chat_template.jinja from .loom/model
    std::string_view bos_token;                // Optional literal BOS prefix (usually added by encoder)
    std::vector<std::string> tools_json;       // Compact JSON object per tool definition
    bool add_generation_prompt = true;
    int enable_thinking = -1;                  // -1 = unset, 0 = false (<think>\n\n</think>\n\n), 1 = true (<think>\n)
    std::string reasoning_effort;              // Muse: low|medium|high|xhigh (empty => template default xhigh)
    std::string current_date;                  // Muse: optional YYYY-MM-DD override (empty => local date)
    std::string cutoff_date;                   // Muse: optional knowledge cutoff override (default 2026-02-28)
};

ChatTemplateKind detect_chat_template_kind(std::string_view template_hint);

// Renders messages (+ optional tools XML block) into prompt text matching
// MiniCPM5's embedded ChatML Jinja template (and compatible Qwen/ChatML models).
std::string render_chat_prompt(const std::vector<ChatMessage>& messages,
                               const ChatRenderOptions& opts = {});

// Parses MiniCPM5 XML tool calls:
//   <function name="fn"><param name="k">v</param></function>
// Handles single/double quotes, flexible whitespace, self-closing tags,
// <parameter> alias, <tool_call> wrappers, CDATA blocks (including nested
// </param>/</function> and surrounding whitespace), XML entities outside CDATA,
// and optional JSON-schema-aware argument typing via `tools_json`.
// Returns the number of extracted tool calls; non-tool text goes to `cleaned_text`.
size_t parse_xml_tool_calls(std::string_view text,
                            const std::vector<std::string>& tools_json,
                            std::string& cleaned_text,
                            std::vector<ToolCallItem>& out_calls);

size_t parse_xml_tool_calls(std::string_view text,
                            std::string& cleaned_text,
                            std::vector<ToolCallItem>& out_calls);

// Parses LFM2 / LFM2.5 Pythonic tool calls:
//   <|tool_call_start|>[func(arg1='val', arg2=42, arg3={"k": "v"})]<|tool_call_end|>
// Handles single/double/triple-quoted strings with escapes, numbers, booleans
// (true/false/True/False), null/None, nested lists/tuples/dicts, multiple calls
// per block, multiple blocks, and optional JSON-schema typing via `tools_json`.
size_t parse_lfm2_tool_calls(std::string_view text,
                             const std::vector<std::string>& tools_json,
                             std::string& cleaned_text,
                             std::vector<ToolCallItem>& out_calls);

size_t parse_lfm2_tool_calls(std::string_view text,
                             std::string& cleaned_text,
                             std::vector<ToolCallItem>& out_calls);

// Parses Inkling-2 tool calls:
//   <|message_model|>fn<|content_invoke_tool_json|>{"name":"fn","args":{...}}<|end_message|>
// Strips matching message control headers from `cleaned_text`.
size_t parse_inkling2_tool_calls(std::string_view text,
                                 const std::vector<std::string>& tools_json,
                                 std::string& cleaned_text,
                                 std::vector<ToolCallItem>& out_calls);

size_t parse_inkling2_tool_calls(std::string_view text,
                                 std::string& cleaned_text,
                                 std::vector<ToolCallItem>& out_calls);

// Parses Muse Glimmer tool calls:
//   <atem:function_calls>
//   <atem:invoke name="fn">
//   <atem:parameter name="k">v</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls>
size_t parse_muse_tool_calls(std::string_view text,
                             const std::vector<std::string>& tools_json,
                             std::string& cleaned_text,
                             std::vector<ToolCallItem>& out_calls);

size_t parse_muse_tool_calls(std::string_view text,
                             std::string& cleaned_text,
                             std::vector<ToolCallItem>& out_calls);

} // namespace loom
