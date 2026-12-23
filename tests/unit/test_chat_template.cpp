#include "loom/chat_template.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace loom;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void test_basic_chatml() {
    std::vector<ChatMessage> msgs = {
        {"developer", "Be concise.", "", {}},
        {"user", "Hi!", "", {}},
        {"assistant", "Hello.", "brief greeting", {}},
        {"user", "2+2?", "", {}},
    };
    ChatRenderOptions opts;
    opts.kind = ChatTemplateKind::ChatML;
    opts.add_generation_prompt = true;
    opts.enable_thinking = 0;
    const std::string p = render_chat_prompt(msgs, opts);
    const std::string expected =
        "<|im_start|>system\nBe concise.<|im_end|>\n"
        "<|im_start|>user\nHi!<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nbrief greeting\n</think>\n\nHello.<|im_end|>\n"
        "<|im_start|>user\n2+2?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    check(p == expected, "basic ChatML multi-turn + no-thinking prompt matches MiniCPM5 template");
}

void test_tools_and_xml_parse() {
    std::vector<ChatMessage> msgs = {
        {"user", "Weather in Paris?", "", {}},
    };
    ChatRenderOptions opts;
    opts.kind = ChatTemplateKind::ChatML;
    opts.tools_json = {R"({"type":"function","name":"get_weather"})"};
    const std::string p = render_chat_prompt(msgs, opts);
    check(p.find("<tools>\n{\"type\":\"function\",\"name\":\"get_weather\"}\n</tools>") != std::string::npos,
          "injects <tools> XML block in system message");
    check(p.find("<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n") != std::string::npos,
          "formats user turn and generation prompt after tools");

    const std::string out =
        "Checking now.\n"
        "<function name=\"get_weather\"><param name=\"city\">Paris</param>"
        "<param name=\"note\"><![CDATA[line1\n<tag>&val]]></param></function>";
    std::string cleaned;
    std::vector<ToolCallItem> calls;
    const size_t n = parse_xml_tool_calls(out, cleaned, calls);
    check(n == 1, "parsed 1 XML tool call");
    check(cleaned == "Checking now.\n", "cleaned text excludes function XML");
    check(calls[0].name == "get_weather", "parsed function name");
    check(calls[0].params.size() == 2, "parsed 2 params");
    check(calls[0].params[0].second == "Paris", "parsed plain param");
    check(calls[0].params[1].second == "line1\n<tag>&val", "parsed CDATA param verbatim");
}

void test_tool_responses_grouped() {
    std::vector<ChatMessage> msgs = {
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    ChatRenderOptions opts;
    opts.add_generation_prompt = true;
    const std::string p = render_chat_prompt(msgs, opts);
    const std::string expected =
        "<|im_start|>user\n<tool_response>\nres1\n</tool_response>\n"
        "<tool_response>\nres2\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n";
    check(p == expected, "consecutive tool messages group into one user turn");
}

void test_zaya_template() {
    const std::string hint = "<|im_start|>...<zyphra_tool_call>...enable_thinking == 'hybrid'";
    check(detect_chat_template_kind(hint) == ChatTemplateKind::Zaya, "detects Zaya chat template");

    std::vector<ChatMessage> msgs = {{"user", "Hi!", "", {}}};
    ChatRenderOptions opts;
    opts.template_hint = hint;
    const std::string p = render_chat_prompt(msgs, opts);
    const std::string expected =
        "<|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\nHi!<|im_end|>\n"
        "<|im_start|>assistant\n thinking";
    check(p == expected, "Zaya default hybrid prompt matches HF template");

    opts.enable_thinking = 0;
    check(render_chat_prompt(msgs, opts) ==
              "<|im_start|>system\n<|im_end|>\n"
              "<|im_start|>user\nHi!<|im_end|>\n"
              "<|im_start|>assistant\n thinking</think>\n\n",
          "Zaya no-thinking prompt matches HF template");

    opts.enable_thinking = 1;
    check(render_chat_prompt(msgs, opts) ==
              "<|im_start|>system\n<|im_end|>\n"
              "<|im_start|>user\nHi!<|im_end|>\n"
              "<|im_start|>assistant\n thinking\n",
          "Zaya thinking prompt matches HF template");
}

void test_harness_xml_edge_cases() {
    // 1. Single quotes, whitespace/newlines, self-closing, <parameter>, <tool_call> wrapper,
    //    CDATA with surrounding newlines, literal </function> and </param> inside CDATA,
    //    XML entities outside CDATA, and <functional> non-tool tag.
    const std::string raw =
        "Note about <functional> text.\n"
        "<tool_call>\n"
        "<function\n  name = 'edit_file' >\n"
        "  <param  name='path'>a&amp;b.xml</param>\n"
        "  <parameter name=\"content\">\n"
        "<![CDATA[<function name=\"fake\"><param name=\"x\">y</param></function>\nend]]>\n"
        "  </parameter>\n"
        "  <param name='empty' />\n"
        "</function>\n"
        "</tool_call>\n"
        "<function name='ping'/>";
    std::string cleaned;
    std::vector<ToolCallItem> calls;
    const size_t n = parse_xml_tool_calls(raw, cleaned, calls);
    check(n == 2, "parsed 2 edge-case XML tool calls");
    check(cleaned.find("<functional>") != std::string::npos, "preserves non-tool <functional> text");
    check(cleaned.find("<tool_call>") == std::string::npos && cleaned.find("</tool_call>") == std::string::npos,
          "strips empty <tool_call> wrapper");
    if (calls.size() == 2) {
        check(calls[0].name == "edit_file", "parsed single-quoted multiline function name");
        check(calls[0].params.size() == 3, "parsed 3 params incl. <parameter> and self-closing");
        check(calls[0].params[0].second == "a&b.xml", "unescaped &amp; outside CDATA");
        check(calls[0].params[1].second == "<function name=\"fake\"><param name=\"x\">y</param></function>\nend",
              "preserved nested </param>/</function> inside whitespace-padded CDATA");
        check(calls[0].params[2].first == "empty" && calls[0].params[2].second.empty(),
              "parsed self-closing empty param");
        check(calls[1].name == "ping" && calls[1].params.empty(), "parsed self-closing zero-arg function");
    }

    // 2. Round-trip CDATA containing literal "]]>".
    ChatMessage assistant_msg;
    assistant_msg.role = "assistant";
    ToolCallItem tc;
    tc.name = "write";
    tc.params.emplace_back("body", "arr[i]]>0\nline2");
    assistant_msg.tool_calls.push_back(tc);
    const std::string rendered = render_chat_prompt({assistant_msg}, ChatRenderOptions{});
    std::string rt_clean;
    std::vector<ToolCallItem> rt_calls;
    check(parse_xml_tool_calls(rendered, rt_clean, rt_calls) == 1 &&
          rt_calls[0].params.size() == 1 &&
          rt_calls[0].params[0].second == "arr[i]]>0\nline2",
          "round-trips literal ]]> inside CDATA verbatim");

    // 3. Schema-aware JSON argument typing (flat Responses API + nested Chat Completions).
    const std::vector<std::string> tools = {
        R"({"type":"function","name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},"threshold":{"type":"number"},"exact":{"type":"boolean"},"tags":{"type":"array"},"meta":{"type":"object"},"opt":{"anyOf":[{"type":"integer"},{"type":"null"}]}}}})",
        R"({"type":"function","function":{"name":"nested_fn","parameters":{"type":"object","properties":{"id":{"type":"string"},"count":{"type":"integer"}}}}})",
    };
    const std::string typed_raw =
        "<function name=\"search\">"
        "<param name=\"query\">123</param>"
        "<param name=\"limit\">25</param>"
        "<param name=\"threshold\">0.75</param>"
        "<param name=\"exact\">true</param>"
        "<param name=\"tags\">[\"a\",\"b\"]</param>"
        "<param name=\"meta\">{\"k\":1}</param>"
        "<param name=\"opt\">null</param>"
        "</function>"
        "<function name=\"nested_fn\">"
        "<param name=\"id\">0042</param>"
        "<param name=\"count\">-3</param>"
        "</function>";
    std::string tclean;
    std::vector<ToolCallItem> tcalls;
    check(parse_xml_tool_calls(typed_raw, tools, tclean, tcalls) == 2, "parsed 2 schema-typed calls");
    if (tcalls.size() == 2) {
        const std::string expected_search =
            R"({"query":"123","limit":25,"threshold":0.75,"exact":true,"tags":["a","b"],"meta":{"k":1},"opt":null})";
        const std::string expected_nested = R"({"id":"0042","count":-3})";
        check(tcalls[0].arguments_json == expected_search, "flat schema produces typed JSON arguments");
        check(tcalls[1].arguments_json == expected_nested, "nested schema keeps string id and types integer count");
    }
}

} // namespace

int main() {
    test_basic_chatml();
    test_tools_and_xml_parse();
    test_tool_responses_grouped();
    test_harness_xml_edge_cases();
    test_zaya_template();
    if (g_failures == 0) {
        std::printf("[test_chat_template] ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[test_chat_template] %d FAILURE(S)\n", g_failures);
    return 1;
}
