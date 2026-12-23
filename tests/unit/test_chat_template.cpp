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

} // namespace

int main() {
    test_basic_chatml();
    test_tools_and_xml_parse();
    test_tool_responses_grouped();
    if (g_failures == 0) {
        std::printf("[test_chat_template] ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[test_chat_template] %d FAILURE(S)\n", g_failures);
    return 1;
}
