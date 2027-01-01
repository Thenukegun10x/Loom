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
        "<|im_start|>assistant\n<think>";
    check(p == expected, "Zaya default hybrid prompt matches HF template");

    opts.enable_thinking = 0;
    check(render_chat_prompt(msgs, opts) ==
              "<|im_start|>system\n<|im_end|>\n"
              "<|im_start|>user\nHi!<|im_end|>\n"
              "<|im_start|>assistant\n<think></think>\n\n",
          "Zaya no-thinking prompt matches HF template");

    opts.enable_thinking = 1;
    check(render_chat_prompt(msgs, opts) ==
              "<|im_start|>system\n<|im_end|>\n"
              "<|im_start|>user\nHi!<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n",
          "Zaya thinking prompt matches HF template");

    // Multi-turn tool definitions + reasoning + <zyphra_tool_call> + tool response.
    opts.enable_thinking = -1;
    opts.tools_json = {
        R"({"type":"function","function":{"name":"bash","description":"Run shell","parameters":{"type":"object","properties":{"command":{"type":"string","description":"cmd"},"timeout":{"type":"integer"}},"required":["command"]}}})",
    };
    ToolCallItem tc;
    tc.name = "bash";
    tc.params = {{"command", "git status"}, {"timeout", "30"}};
    tc.arguments_json = R"({"command":"git status","timeout":30})";
    std::vector<ChatMessage> tool_msgs = {
        {"system", "Sys.", "", {}},
        {"user", "Status?", "", {}},
        {"assistant", "", "Checking.", {tc}},
        {"tool", "clean", "", {}},
        {"user", "Thanks", "", {}},
    };
    const std::string tp = render_chat_prompt(tool_msgs, opts);
    const std::string expected_tp =
        "<|im_start|>system\nSys.\n\n"
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        "<function>\n<name>bash</name>\n<description>Run shell</description>\n<parameters>\n"
        "<parameter>\n<name>command</name>\n<type>string</type>\n<description>cmd</description>\n</parameter>\n"
        "<parameter>\n<name>timeout</name>\n<type>integer</type>\n</parameter>\n"
        "<required>[\"command\"]</required>\n</parameters>\n</function>\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<zyphra_tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
        "</function>\n</zyphra_tool_call>\n\n"
        "<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <zyphra_tool_call></zyphra_tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT><|im_end|>\n"
        "<|im_start|>user\nStatus?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nChecking.\n</think>\n\n"
        "<zyphra_tool_call>\n<function=bash>\n<parameter=command>\ngit status\n</parameter>\n"
        "<parameter=timeout>\n30\n</parameter>\n</function>\n</zyphra_tool_call>\n<|im_end|>\n"
        "<|im_start|>user\n<zyphra_tool_response>\nclean\n</zyphra_tool_response>\n<|im_end|>\n"
        "<|im_start|>user\nThanks<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    check(tp == expected_tp, "Zaya multi-turn tools prompt matches HF template byte-for-byte");

    // Parse Zaya <zyphra_tool_call><function=...> output with schema typing and raw && preservation.
    const std::string zout =
        "Let me check.\n"
        "<zyphra_tool_call>\n"
        "<function=bash>\n"
        "<parameter=command>\ngit status --short && echo ok\n</parameter>\n"
        "<parameter=timeout>\n30\n</parameter>\n"
        "</function>\n"
        "</zyphra_tool_call>";
    std::string zclean;
    std::vector<ToolCallItem> zcalls;
    check(parse_xml_tool_calls(zout, opts.tools_json, zclean, zcalls) == 1, "parsed 1 Zaya tool call");
    check(zclean.find("<zyphra_tool_call>") == std::string::npos &&
              zclean.find("</zyphra_tool_call>") == std::string::npos,
          "strips empty <zyphra_tool_call> wrapper");
    check(zclean == "Let me check.\n", "preserves pre-tool text cleanly");
    if (zcalls.size() == 1) {
        check(zcalls[0].name == "bash", "parsed Zaya function= name");
        check(zcalls[0].params.size() == 2, "parsed 2 Zaya parameter= entries");
        check(zcalls[0].params[0].first == "command" &&
                  zcalls[0].params[0].second == "git status --short && echo ok",
              "strips one edge newline and preserves raw &&");
        check(zcalls[0].arguments_json == R"({"command":"git status --short && echo ok","timeout":30})",
              "produces schema-typed JSON for Zaya tool call");
    }

    // Fallback when only arguments_json is set (no params).
    ToolCallItem tc_json_only;
    tc_json_only.name = "bash";
    tc_json_only.arguments_json = R"({"command":"ls","timeout":5})";
    const std::string json_only_prompt = render_chat_prompt({{"assistant", "", "", {tc_json_only}}}, opts);
    check(json_only_prompt.find("<parameter=command>\nls\n</parameter>\n<parameter=timeout>\n5\n</parameter>") !=
              std::string::npos &&
              json_only_prompt.find("<parameter=arguments>") == std::string::npos,
          "Zaya expands arguments_json into parameter tags instead of <parameter=arguments>");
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

void test_lfm2_template_and_tool_parse() {
    const std::string hint =
        "{{- bos_token -}}<|tool_call_start|>[fn(k='v')]<|tool_call_end|><think>";
    check(detect_chat_template_kind(hint) == ChatTemplateKind::Lfm2, "detects LFM2 chat template");

    ChatRenderOptions opts;
    opts.kind = ChatTemplateKind::Auto;
    opts.template_hint = hint;
    opts.tools_json = {
        R"({"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"},"dry_run":{"type":"boolean"}}}}})"
    };
    ToolCallItem tc;
    tc.name = "shell";
    tc.arguments_json = R"({"command":"echo hello","timeout":30})";
    const std::vector<ChatMessage> msgs = {
        {"user", "just use the shell and use echo hello", "", {}},
        {"assistant", "", "Thinking.", {tc}},
        {"tool", "hello", "", {}},
    };
    const std::string rendered = render_chat_prompt(msgs, opts);
    const std::string expected =
        "<|im_start|>system\nList of tools: [" + opts.tools_json[0] + "]<|im_end|>\n"
        "<|im_start|>user\njust use the shell and use echo hello<|im_end|>\n"
        "<|im_start|>assistant\n<think>Thinking.</think><|tool_call_start|>[shell(command='echo hello', timeout=30)]<|tool_call_end|><|im_end|>\n"
        "<|im_start|>tool\nhello<|im_end|>\n"
        "<|im_start|>assistant\n";
    check(rendered == expected, "LFM2 multi-turn template matches jinja format");

    // Simple screenshot case.
    std::string cleaned;
    std::vector<ToolCallItem> calls;
    check(parse_lfm2_tool_calls("<|tool_call_start|>[shell(command='echo hello')]<|tool_call_end|>",
                                opts.tools_json, cleaned, calls) == 1,
          "parses screenshot LFM2 shell tool call");
    check(cleaned.empty(), "strips LFM2 tool call tag cleanly");
    if (calls.size() == 1) {
        check(calls[0].name == "shell", "LFM2 tool call name");
        check(calls[0].arguments_json == R"({"command":"echo hello"})", "LFM2 tool call JSON args");
    }

    // Multiple calls, escapes, Python literals, nested dict/list, surrounding text.
    const std::string complex =
        "Running now.\n"
        "<|tool_call_start|>["
        "shell(command='echo \"hi\" && printf \\'ok\\'', timeout=15, dry_run=False), "
        "search(query=\"a\\nb\", tags=['x', 'y'], meta={'k': True, 'v': None, 'n': 3.5})"
        "]<|tool_call_end|>\nDone.";
    check(parse_lfm2_tool_calls(complex, opts.tools_json, cleaned, calls) == 2,
          "parses 2 complex LFM2 tool calls");
    check(cleaned == "Running now.\n\nDone.", "preserves pre/post text around LFM2 tool block");
    if (calls.size() == 2) {
        check(calls[0].name == "shell" &&
                  calls[0].arguments_json == R"({"command":"echo \"hi\" && printf 'ok'","timeout":15,"dry_run":false})",
              "LFM2 handles escaped quotes, &&, int, and Python False");
        check(calls[1].name == "search" &&
                  calls[1].arguments_json == R"({"query":"a\nb","tags":["x","y"],"meta":{"k":true,"v":null,"n":3.5}})",
              "LFM2 handles double quotes, lists, dicts, True, None, float");
    }

    // Unclosed tag is left intact.
    const std::string unclosed = "<|tool_call_start|>[shell(command='echo hi')";
    check(parse_lfm2_tool_calls(unclosed, opts.tools_json, cleaned, calls) == 0 && cleaned == unclosed,
          "leaves unclosed LFM2 tool call untouched");
}

void test_lfm3_template_and_tool_parse() {
    const std::string vl_hint =
        "{{- bos_token -}}\n"
        "{%- set enable_thinking = enable_thinking | default(true) -%}\n"
        "{%- macro render_tool_calls(tool_calls) -%}\n"
        "{{- \"<tool_call>\\n<function=\" + func[\"name\"] + \">\\n\" -}}\n"
        "{{- \"<parameter=\" + arg_name + \">\\n\" -}}";
    const std::string omni_hint =
        "{{- bos_token -}}\n"
        "{%- set enable_thinking = enable_thinking | default(false) -%}\n"
        "{%- macro render_tool_calls(tool_calls) -%}\n"
        "{{- \"<tool_call>\\n<function=\" + func[\"name\"] + \">\\n\" -}}\n"
        "{{- \"<parameter=\" + arg_name + \">\\n\" -}}";
    check(detect_chat_template_kind(vl_hint) == ChatTemplateKind::Lfm3, "detects LFM3-VL chat template");
    check(detect_chat_template_kind(omni_hint) == ChatTemplateKind::Lfm3, "detects LFM3-Omni chat template");

    ChatRenderOptions opts;
    opts.kind = ChatTemplateKind::Auto;
    opts.template_hint = vl_hint;
    opts.tools_json = {
        R"({"type":"function","function":{"name":"shell","description":"Run shell","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})",
        R"({"type":"function","name":"hidden","defer_loading":true})",
    };
    ToolCallItem tc;
    tc.name = "shell";
    tc.arguments_json = R"({"command":"echo hello"})";
    const std::vector<ChatMessage> msgs = {
        {"system", "You are helpful.", "", {}},
        {"user", "test shell", "", {}},
        {"assistant", "", "Need shell.", {tc}},
        {"tool", "hello", "", {}},
    };
    const std::string rendered_vl = render_chat_prompt(msgs, opts);
    const std::string expected_vl =
        "<|im_start|>system\nYou are helpful.\n\n"
        "<tools>\n"
        "{\"description\": \"Run shell\", \"name\": \"shell\", \"parameters\": {\"properties\": {\"command\": {\"type\": \"string\"}}, \"type\": \"object\"}}\n"
        "</tools><|im_end|>\n"
        "<|im_start|>user\ntest shell<|im_end|>\n"
        "<|im_start|>assistant\n<think>Need shell.</think><tool_call>\n<function=shell>\n<parameter=command>\necho hello\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>tool\n<tool_response>\nhello\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    check(rendered_vl == expected_vl, "LFM3-VL multi-turn tools prompt matches jinja format");

    // Verify thinking is stripped on assistant turns before the last user message.
    const std::vector<ChatMessage> msgs_strip = {
        {"user", "q1", "", {}},
        {"assistant", "a1", "old thought", {}},
        {"user", "q2", "", {}},
    };
    const std::string rendered_strip = render_chat_prompt(msgs_strip, opts);
    check(rendered_strip.find("<|im_start|>assistant\n<think></think>a1<|im_end|>\n") != std::string::npos,
          "LFM3 strips thinking before last user message");

    ChatRenderOptions omni_opts;
    omni_opts.kind = ChatTemplateKind::Auto;
    omni_opts.template_hint = omni_hint;
    const std::string rendered_omni = render_chat_prompt({{"user", "hi", "", {}}}, omni_opts);
    check(rendered_omni == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>",
          "LFM3-Omni defaults to thinking off (<think></think>)");

    // Verify native LFM3 output parses cleanly into function_call JSON with empty wrapper stripped.
    const std::string lfm3_out =
        "<tool_call>\n<function=shell>\n<parameter=command>\necho hello\n</parameter>\n</function>\n</tool_call>";
    std::string cleaned;
    std::vector<ToolCallItem> calls;
    check(parse_xml_tool_calls(lfm3_out, opts.tools_json, cleaned, calls) == 1,
          "parses native LFM3 XML tool call");
    check(cleaned.empty(), "strips LFM3 <tool_call> wrapper cleanly");
    if (calls.size() == 1) {
        check(calls[0].name == "shell", "LFM3 tool call name");
        check(calls[0].arguments_json == R"({"command":"echo hello"})", "LFM3 tool call JSON args");
    }
}

void test_inkling2_template_and_tool_parse() {
    const std::string hint =
        "<|message_user|><|content_text|>Thinking effort level: <|content_invoke_tool_json|><|end_message|>";
    check(detect_chat_template_kind(hint) == ChatTemplateKind::Inkling2, "detects Inkling-2 chat template");

    ChatRenderOptions opts;
    opts.kind = ChatTemplateKind::Auto;
    opts.template_hint = hint;
    opts.tools_json = {
        R"({"type":"function","name":"shell","description":"Run shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}})"
    };
    ToolCallItem tc;
    tc.call_id = "call_9";
    tc.name = "shell";
    tc.arguments_json = R"({"command":"echo hello","timeout":10})";
    const std::vector<ChatMessage> msgs = {
        {"user", "run echo hello", "", {}},
        {"assistant", "", "Let me call shell.", {tc}},
        {"tool", "hello", "", {}, "call_9", ""},
    };
    const std::string rendered = render_chat_prompt(msgs, opts);
    const std::string expected =
        "<|message_system|>tool_declare<|content_xml|>"
        R"([{"description":"Run shell","name":"shell","parameters":{"properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"type":"object"},"type":"function"}])"
        "<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        "<|message_user|><|content_text|>run echo hello<|end_message|>"
        "<|message_model|><|content_thinking|>Let me call shell.<|end_message|>"
        "<|message_model|>shell<|content_invoke_tool_json|>"
        R"({"name":"shell","args":{"command":"echo hello","timeout":10}})"
        "<|end_message|>"
        "<|content_model_end_sampling|>"
        "<|message_tool|>shell<|content_text|>hello<|end_message|>";
    check(rendered == expected, "Inkling-2 multi-turn tools prompt matches jinja format");

    // Parse native Inkling-2 tool invocation.
    const std::string raw =
        "<|message_model|>shell<|content_invoke_tool_json|>"
        R"({"name":"shell","args":{"command":"echo hello","timeout":10}})"
        "<|end_message|>";
    std::string cleaned;
    std::vector<ToolCallItem> calls;
    check(parse_inkling2_tool_calls(raw, opts.tools_json, cleaned, calls) == 1,
          "parses native Inkling-2 tool call");
    check(cleaned.empty(), "strips Inkling-2 tool call headers cleanly");
    if (calls.size() == 1) {
        check(calls[0].name == "shell", "Inkling-2 tool call name");
        check(calls[0].arguments_json == R"({"command":"echo hello","timeout":10})",
              "Inkling-2 tool call JSON args");
    }

    // Multiple calls + surrounding text + unclosed left intact.
    const std::string multi =
        "Running."
        "<|message_model|>shell<|content_invoke_tool_json|>{\"name\":\"shell\",\"args\":{\"command\":\"ls\"}}<|end_message|>"
        "<|message_model|>shell<|content_invoke_tool_json|>{\"name\":\"shell\",\"args\":{\"command\":\"pwd\"}}<|end_message|>";
    check(parse_inkling2_tool_calls(multi, opts.tools_json, cleaned, calls) == 2 && cleaned == "Running.",
          "parses multiple Inkling-2 tool calls preserving text");
    const std::string unclosed = "<|message_model|>shell<|content_invoke_tool_json|>{\"name\":\"shell\"";
    check(parse_inkling2_tool_calls(unclosed, opts.tools_json, cleaned, calls) == 0 && cleaned == unclosed,
          "leaves unclosed Inkling-2 tool call intact");
}

void test_dory2_template_and_tool_parse() {
    const std::string hint =
        "{% macro render_extra_keys(json_dict, handled_keys) %}{% endmacro %}"
        "{%- set truncate_history_thinking = True %}"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n";
    check(detect_chat_template_kind(hint) == ChatTemplateKind::Dory2, "detects Dory2 template");

    ChatRenderOptions opts;
    opts.template_hint = hint;
    opts.add_generation_prompt = true;
    opts.enable_thinking = -1; // default True -> <think>\n
    const std::string r_think = render_chat_prompt({{"user", "Hi", "", {}}}, opts);
    check(r_think ==
              "<|im_start|>system\n<|im_end|>\n"
              "<|im_start|>user\nHi<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n",
          "Dory2 default thinking prompt matches jinja");

    opts.enable_thinking = 0;
    const std::string r_nothink = render_chat_prompt({{"user", "Hi", "", {}}}, opts);
    check(r_nothink ==
              "<|im_start|>system\n<|im_end|>\n"
              "<|im_start|>user\nHi<|im_end|>\n"
              "<|im_start|>assistant\n<think></think>",
          "Dory2 no-thinking prompt matches jinja");

    opts.tools_json = {
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}}})"
    };
    ToolCallItem tc;
    tc.call_id = "call_1";
    tc.name = "get_weather";
    tc.arguments_json = R"({"city":"Paris"})";
    opts.enable_thinking = 1;
    opts.add_generation_prompt = false;
    const std::vector<ChatMessage> msgs = {
        {"user", "Weather in Paris?", "", {}},
        {"assistant", "Calling tool.", "Need weather.", {tc}},
        {"tool", "{\"temp\":20}", "", {}, "call_1", ""},
        {"tool", "{\"wind\":5}", "", {}, "call_2", ""},
        {"user", "Thanks", "", {}},
    };
    const std::string r_tools = render_chat_prompt(msgs, opts);
    check(r_tools.find("<tools>\n<function>\n<name>get_weather</name>\n<description>Get weather</description>") !=
              std::string::npos,
          "Dory2 renders XML tool definition");
    check(r_tools.find("<|im_start|>assistant\n<think></think>Calling tool.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n") !=
              std::string::npos,
          "Dory2 truncates history thinking before last user turn and formats tool call");
    check(r_tools.find("<|im_start|>user\n<tool_response>\n{\"temp\":20}\n</tool_response>\n<tool_response>\n{\"wind\":5}\n</tool_response>\n<|im_end|>\n") !=
              std::string::npos,
          "Dory2 groups consecutive tool responses inside one user turn");
}

void test_muse_template_and_tool_parse() {
    const std::string hint =
        "{% macro render_valid_recipients(tools) %}{% endmacro %}"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">";
    check(detect_chat_template_kind(hint) == ChatTemplateKind::Muse, "detects Muse chat template");

    ChatRenderOptions opts;
    opts.template_hint = hint;
    opts.bos_token = "<|begin_of_text|>";
    opts.add_generation_prompt = true;
    opts.reasoning_effort = "low";
    opts.current_date = "2026-01-01";
    const std::string simple = render_chat_prompt({{"user", "Hello", "", {}}}, opts);
    check(simple.find("<|begin_of_text|><|start|>system<|message|>You are an open source large language model "
                      "trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: "
                      "2026-01-01.\n\nReasoning strength: 8.") == 0,
          "Muse system block header/date/reasoning strength matches jinja");
    check(simple.find("\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"
                      "<|start|>user<|message|>Hello<|eot|><|start|>assistant") != std::string::npos,
          "Muse simple user prompt matches jinja");

    opts.tools_json = {
        R"({"type":"function","function":{"name":"shell","description":"Run a shell command","parameters":{"properties":{"command":{"description":"cmd","type":"string"}},"required":["command"],"type":"object"}}})"
    };
    opts.reasoning_effort = "high";
    opts.add_generation_prompt = true;
    ToolCallItem tc;
    tc.call_id = "call_1";
    tc.name = "shell";
    tc.arguments_json = R"({"command":"echo hi"})";
    tc.params = {{"command", "echo hi"}};
    const std::vector<ChatMessage> msgs = {
        {"system", "You are a test. Reasoning effort high", "", {}},
        {"user", "Run echo <|x|>", "", {}},
        {"assistant", "", "thinking...", {tc}},
        {"tool", "hi\n", "", {}, "call_1", ""},
        {"assistant", "Done <image>", "r2", {}},
        {"user", "Thanks", "", {}},
    };
    const std::string multi = render_chat_prompt(msgs, opts);
    check(multi.find("You are a test. Reasoning strength high\n\nIn this environment you have access to a set of "
                     "tools") != std::string::npos,
          "Muse instructions replace Reasoning effort and include tool defs");
    check(multi.find("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas\n"
                     "{\"name\": \"shell\", \"description\": \"Run a shell command\", \"parameters\": "
                     "{\"properties\": {\"command\": {\"description\": \"cmd\", \"type\": \"string\"}}, "
                     "\"required\": [\"command\"], \"type\": \"object\", \"additionalProperties\": false}}") !=
              std::string::npos,
          "Muse tool JSONSchema line matches jinja");
    check(multi.find("Reasoning strength: 256.") != std::string::npos, "Muse high reasoning strength");
    check(multi.find("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., shell)\", \"user\".") !=
              std::string::npos,
          "Muse valid recipients includes function example");
    check(multi.find("<|start|>user<|message|>Run echo < |x|><|eot|>"
                     "<|start|>assistant to=self<|message|>thinking...<|eom|>"
                     "<|start|>assistant to=shell<|message|><atem:function_calls>\n"
                     "<atem:invoke name=\"shell\">\n"
                     "<atem:parameter name=\"command\">echo hi</atem:parameter>\n"
                     "</atem:invoke>\n</atem:function_calls><|eot|>"
                     "<|start|>tool shell<|message|><tool_output name=\"shell\">\nhi\n\n</tool_output><|eot|>"
                     "<|start|>assistant to=self<|message|>r2<|eom|>"
                     "<|start|>assistant to=user<|message|>Done < image><|eot|>"
                     "<|start|>user<|message|>Thanks<|eot|><|start|>assistant") != std::string::npos,
          "Muse multi-turn reasoning/tool/tool-output/escaping matches jinja");

    // Instructions that mention reasoning strength suppress the default line.
    ChatRenderOptions opts2;
    opts2.template_hint = hint;
    opts2.add_generation_prompt = false;
    opts2.current_date = "2026-01-01";
    const std::string suppress =
        render_chat_prompt({{"system", "Use reasoning strength: custom", "", {}}}, opts2);
    check(suppress.find("Reasoning strength: 512.") == std::string::npos &&
              suppress.find("Use reasoning strength: custom") != std::string::npos,
          "Muse honors instructions-provided reasoning strength");

    // Parse native Muse atem tool calls.
    const std::string raw =
        "before\n<atem:function_calls>\n<atem:invoke name=\"shell\">\n"
        "<atem:parameter name=\"command\">echo hi</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\nafter";
    std::string cleaned;
    std::vector<ToolCallItem> calls;
    check(parse_muse_tool_calls(raw, opts.tools_json, cleaned, calls) == 1,
          "parses native Muse atem tool call");
    check(calls.size() == 1 && calls[0].name == "shell", "Muse tool call name");
    check(calls[0].arguments_json == R"({"command":"echo hi"})", "Muse string tool args");
    check(cleaned.find("before") != std::string::npos && cleaned.find("after") != std::string::npos &&
              cleaned.find("<atem:") == std::string::npos && calls[0].call_id.size() > 0,
          "Muse tool call stripped from text");

    const std::vector<std::string> typed_tools = {
        R"({"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"count":{"type":"integer"},"flag":{"type":"boolean"}}}}})"
    };
    const std::string raw_typed =
        "<atem:function_calls>\n<atem:invoke name=\"calc\">\n"
        "<atem:parameter name=\"count\">3</atem:parameter>\n"
        "<atem:parameter name=\"flag\">true</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    check(parse_muse_tool_calls(raw_typed, typed_tools, cleaned, calls) == 1,
          "parses typed Muse atem tool call");
    check(calls[0].arguments_json == R"({"count":3,"flag":true})", "Muse typed tool args");

    const std::string unclosed = "text <atem:function_calls><atem:invoke name=\"x\">";
    check(parse_muse_tool_calls(unclosed, cleaned, calls) == 0 && cleaned == unclosed,
          "unclosed Muse tool call left untouched");
}

} // namespace

int main() {
    test_basic_chatml();
    test_tools_and_xml_parse();
    test_tool_responses_grouped();
    test_harness_xml_edge_cases();
    test_zaya_template();
    test_lfm2_template_and_tool_parse();
    test_lfm3_template_and_tool_parse();
    test_inkling2_template_and_tool_parse();
    test_dory2_template_and_tool_parse();
    test_muse_template_and_tool_parse();
    if (g_failures == 0) {
        std::printf("[test_chat_template] ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[test_chat_template] %d FAILURE(S)\n", g_failures);
    return 1;
}
