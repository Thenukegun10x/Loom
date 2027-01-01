#include "loom/chat_template.hpp"
#include "loom/engine.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace loom;

namespace {

std::string drafter_type_name(const DraftInfo& di) {
    std::string lower;
    lower.reserve(di.arch.size());
    for (unsigned char ch : di.arch) lower.push_back(static_cast<char>(std::tolower(ch)));
    if (lower.find("dflash2") != std::string::npos) return "DFlash2";
    if (lower.find("dflash") != std::string::npos) return "DFlash";
    if (lower.find("dspark") != std::string::npos) return "DSpark";
    if (!di.arch.empty()) return di.arch;
    return "Draft";
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::strtol(tok.c_str(), nullptr, 10)));
    }
    return out;
}

void print_usage() {
    std::printf(
        "Usage: loom_run --model <path> [options]\n"
        "Options:\n"
        "  --model <path>          Model .loom container or safetensors directory (required)\n"
        "  --draft <path>          Companion drafter .loom (DSpark/DFlash)\n"
        "  --draft-window <n>      Drafter context window\n"
        "  --draft-cap <n>         Max speculative drafts per step (Zaya: 1..7; Dory2 MTP: 1..8, typically slower than AR)\n"
        "  --conf-threshold <f>    Draft confidence threshold\n"
        "  --no-draft              Disable speculative drafting (force AR)\n"
        "  --kv-dtype <bf16|int8>  KV cache dtype (default: bf16)\n"
        "  --loops <n>             Dory2: recurrent loop count (1..8, default: model config, typically 4)\n"
        "  --draft-loops <n>       Dory2: MTP draft loop count (1..loops-1; default 1; requires --loops >= 2; typically slower than AR)\n"
        "  --last-loop             Dory2: share 1 KV slot across loops (last-loop KV, 2.5x smaller at K=4)\n"
        "  --expert-cache-gb <f>   Offload routed MoE experts to pinned RAM with VRAM LRU cache budget (GB); omit for resident\n"
        "  --les-k <auto|0|n>      Look-ahead expert prefetch top-K (default: auto; 0=off, max 32)\n"
        "  --les-max-copy <n>      Cap speculative LES H2D copies per layer (default: 0=auto-tuned)\n"
        "  --gpu-paging <auto|on|off>  GPU-managed single-graph expert paging (default: auto)\n"
        "  --offload-embeddings    Pin untied BF16 input embedding table in RAM (saves VRAM; on Inkling auto-enabled when --expert-cache-gb > 0)\n"
        "  --max-seq <n>           Maximum sequence length (default: 4096)\n"
        "  --chunk-size <n>        Prefill chunk size\n"
        "  --prompt <text>         Prompt text (uses embedded chat template unless --raw-prompt)\n"
        "  --prompt-file <path>    Read prompt text from UTF-8 file (for long prompts)\n"
        "  --prompt-ids <csv>      Comma-separated token IDs\n"
        "  --raw-prompt            Bypass chat templating\n"
        "  --enable-thinking       Enable thinking/reasoning mode\n"
        "  --no-thinking           Disable thinking/reasoning mode\n"
        "  --max-new <n>           Maximum new tokens to generate (default: 32)\n"
        "  --temperature <f>       Sampling temperature (0 = greedy)\n"
        "  --top-k <n>             Top-k sampling\n"
        "  --top-p <f>             Top-p nucleus sampling\n"
        "  --min-p <f>             Min-p sampling\n"
        "  --repeat-penalty <f>    Repetition penalty\n"
        "  --seed <n>              RNG seed\n"
        "  --ignore-eos            Continue past EOS tokens\n"
        "  --prefix-cache <path>   Prefix cache file path\n"
        "  --vision <path>         Companion .vloom vision encoder\n"
        "  --dump-logits <path>    Dump final logits to file\n"
        "  --profile               Print per-node GPU profile\n"
        "  --version               Print version and exit\n"
        "  --help, -h              Show this help and exit\n");
}

} // namespace

int main(int argc, char** argv) {
    EngineConfig ecfg;
    std::string prompt_csv = "0";
    std::string prompt_text;
    std::string prompt_file;
    bool prompt_text_set = false;
    bool raw_prompt = false;
    int enable_thinking = -1;
    std::string dump_logits_path;
    std::string prefix_cache_path;
    int max_new = 32;
    bool ignore_eos = false;
    bool no_draft = false;
    bool do_profile = false;
    double temperature_cli = 0.0;
    bool temperature_set = false;
    int32_t top_k_cli = 0;
    bool top_k_set = false;
    double top_p_cli = 1.0;
    bool top_p_set = false;
    double min_p_cli = 0.0;
    bool min_p_set = false;
    double repeat_penalty_cli = 1.0;
    uint64_t seed_cli = 0x4C4F4F4DULL;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) ecfg.model_path = argv[++i];
        else if (a == "--draft" && i + 1 < argc) ecfg.draft_model_path = argv[++i];
        else if (a == "--draft-window" && i + 1 < argc) ecfg.draft_window = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--draft-cap" && i + 1 < argc) ecfg.draft_cap = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--conf-threshold" && i + 1 < argc) ecfg.conf_threshold = std::strtod(argv[++i], nullptr);
        else if (a == "--prefix-cache" && i + 1 < argc) prefix_cache_path = argv[++i];
        else if (a == "--vision" && i + 1 < argc) ecfg.vision_path = argv[++i];
        else if (a == "--kv-dtype" && i + 1 < argc) ecfg.kv_dtype = argv[++i];
        else if (a == "--loops" && i + 1 < argc) {
            const int lv = std::atoi(argv[++i]);
            if (lv < 1 || lv > 8) {
                std::fprintf(stderr, "invalid --loops %d (expected 1..8)\n", lv);
                return 2;
            }
            ecfg.loops = lv;
        }
        else if (a == "--draft-loops" && i + 1 < argc) {
            const int lv = std::atoi(argv[++i]);
            if (lv < 1 || lv > 7) {
                std::fprintf(stderr, "invalid --draft-loops %d (expected 1..7)\n", lv);
                return 2;
            }
            ecfg.draft_loops = lv;
        }
        else if (a == "--last-loop") ecfg.last_loop = true;
        else if (a == "--expert-cache-gb" && i + 1 < argc) ecfg.expert_cache_gb = std::strtod(argv[++i], nullptr);
        else if (a == "--les-k" && i + 1 < argc) {
            const std::string v = argv[++i];
            ecfg.les_k = (v == "auto") ? -1 : static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10));
        }
        else if (a == "--les-max-copy" && i + 1 < argc) ecfg.les_max_copy = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--gpu-paging" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "auto") ecfg.gpu_paging = -1;
            else if (v == "off" || v == "0") ecfg.gpu_paging = 0;
            else if (v == "on" || v == "1") ecfg.gpu_paging = 1;
            else { std::fprintf(stderr, "invalid --gpu-paging value: %s (expected auto|on|off)\n", v.c_str()); return 1; }
        }
        else if (a == "--cpu-miss") ecfg.cpu_miss = true;
        else if (a == "--cpu-miss-threads" && i + 1 < argc) ecfg.cpu_miss_threads = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--offload-embeddings") ecfg.offload_embeddings = true;
        else if (a == "--act-group" && i + 1 < argc) ecfg.act_group = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) { prompt_text = argv[++i]; prompt_text_set = true; }
        else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
        else if (a == "--raw-prompt") raw_prompt = true;
        else if (a == "--enable-thinking") enable_thinking = 1;
        else if (a == "--no-thinking") enable_thinking = 0;
        else if (a == "--max-new" && i + 1 < argc) max_new = std::max(1, static_cast<int>(std::strtol(argv[++i], nullptr, 10)));
        else if (a == "--max-seq" && i + 1 < argc) ecfg.max_seq = std::max<uint32_t>(64, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        else if (a == "--chunk-size" && i + 1 < argc) ecfg.chunk_size = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--temperature" && i + 1 < argc) { temperature_cli = std::strtod(argv[++i], nullptr); temperature_set = true; }
        else if (a == "--top-k" && i + 1 < argc) { top_k_cli = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10)); top_k_set = true; }
        else if (a == "--top-p" && i + 1 < argc) { top_p_cli = std::strtod(argv[++i], nullptr); top_p_set = true; }
        else if (a == "--min-p" && i + 1 < argc) { min_p_cli = std::strtod(argv[++i], nullptr); min_p_set = true; }
        else if (a == "--repeat-penalty" && i + 1 < argc) repeat_penalty_cli = std::strtod(argv[++i], nullptr);
        else if (a == "--seed" && i + 1 < argc) seed_cli = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--no-draft") no_draft = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--version") {
            std::printf("loom_run %s\n", LOOM_VERSION_STRING);
            return 0;
        }
        else if (a == "--help" || a == "-h") {
            print_usage();
            return 0;
        }
    }

    if (ecfg.model_path.empty()) {
        std::fprintf(stderr, "[loom_run] --model <path> is required (use --help for usage)\n");
        return 2;
    }
    {
        int child_rc = 0;
        if (maybe_reexec_single_hip_device(ecfg, child_rc)) return child_rc;
    }
    if (!prompt_file.empty()) {
        if (prompt_text_set) {
            std::fprintf(stderr, "[loom_run] specify only one of --prompt or --prompt-file\n");
            return 2;
        }
        std::ifstream pin(prompt_file, std::ios::binary);
        if (!pin) {
            std::fprintf(stderr, "[loom_run] failed opening --prompt-file: %s\n", prompt_file.c_str());
            return 2;
        }
        prompt_text.assign((std::istreambuf_iterator<char>(pin)), std::istreambuf_iterator<char>());
        prompt_text_set = true;
    }

    if ((top_k_set || top_p_set || min_p_set) && !temperature_set) temperature_cli = 1.0;
    SamplerConfig sampler_cfg;
    sampler_cfg.temperature = temperature_cli;
    sampler_cfg.top_k = top_k_cli;
    sampler_cfg.top_p = top_p_cli;
    sampler_cfg.min_p = min_p_cli;
    sampler_cfg.repetition_penalty = repeat_penalty_cli;
    sampler_cfg.seed = seed_cli;

    std::unique_ptr<LoomEngine> engine;
    if (Status st = LoomEngine::create(ecfg, engine); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return (st.code == StatusCode::InvalidArg) ? 2 : 1;
    }

    std::fprintf(stderr, "[loom_run] device %d: %s (%s)\n",
                 engine->device_index(), engine->device_name().c_str(), engine->device_arch().c_str());
    if (!engine->vision_summary().empty()) {
        std::fprintf(stderr, "[loom_run] verified .vloom companion: %s\n", engine->vision_summary().c_str());
    }
    std::fprintf(stderr, "[loom_run] loaded %zu tensors (%.2f GB) in %.1f ms%s\n",
                 engine->tensor_count(),
                 static_cast<double>(engine->weight_vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                 engine->load_ms(),
                 engine->is_loom_container() ? " [loom]" : " [safetensors]");

    std::vector<int32_t> prompt_ids;
    if (prompt_text_set) {
        if (!engine->has_tokenizer()) {
            std::fprintf(stderr, "[loom_run] --prompt requires tokenizer.json in --model dir or embedded TTOK\n");
            return 1;
        }
        std::string prompt_src = prompt_text;
        bool used_chat_template = false;
        if (!raw_prompt && !engine->chat_template().empty()) {
            std::vector<ChatMessage> msgs = {{"user", prompt_text, "", {}}};
            ChatRenderOptions ropts;
            ropts.kind = ChatTemplateKind::Auto;
            ropts.template_hint = engine->chat_template();
            ropts.add_generation_prompt = true;
            ropts.enable_thinking = enable_thinking;
            prompt_src = render_chat_prompt(msgs, ropts);
            used_chat_template = true;
        }
        if (Status st = engine->tokenizer().encode(prompt_src, prompt_ids, true); !st) {
            std::fprintf(stderr, "[loom_run] tokenize failed: %s\n", st.message.c_str());
            return 1;
        }
        const int32_t bos = engine->model_config().bos_token_id;
        if (bos >= 0 && (prompt_ids.empty() || prompt_ids[0] != bos)) {
            prompt_ids.insert(prompt_ids.begin(), bos);
        }
        std::fprintf(stderr, "[loom_run] tokenized --prompt%s: %zu ids\n",
                     used_chat_template ? " (chat template)" : "", prompt_ids.size());
    } else {
        prompt_ids = parse_csv_ids(prompt_csv);
    }

    std::string drafter_type = "Draft";
    if (engine->has_draft()) {
        const DraftInfo& di = engine->draft_info();
        if (di.arch == "dory2-loop-draft") {
            drafter_type = "Dory2 loop_draft";
            std::fprintf(stderr, "[loom_run] Dory2 self-speculative loop_draft: draft_loops=%lld drafts/step=%lld verify_rows=%lld (%.2f MB)\n",
                         static_cast<long long>(di.num_layers), static_cast<long long>(di.draft_steps),
                         static_cast<long long>(di.draft_steps + 1),
                         static_cast<double>(di.vram_bytes) / (1024.0 * 1024.0));
        } else if (di.single_forward) {
            drafter_type = "Zaya single-forward";
            std::fprintf(stderr, "[loom_run] Zaya single-forward diffusion: canvas_rows=%lld verify_rows=%lld drafts/step=%lld markov_rank=%lld\n",
                         static_cast<long long>(di.block_size), static_cast<long long>(di.draft_steps + 1),
                         static_cast<long long>(di.draft_steps), static_cast<long long>(di.markov_rank));
        } else {
            drafter_type = drafter_type_name(di);
            std::fprintf(stderr, "[loom_run] %s drafter: arch=%s L=%lld hidden=%lld block=%lld taps=%zu markov_rank=%lld own_embed=%d own_lm_head=%d (%.2f MB)\n",
                         drafter_type.c_str(), di.arch.c_str(), static_cast<long long>(di.num_layers),
                         static_cast<long long>(di.hidden_size), static_cast<long long>(di.block_size),
                         di.num_taps, static_cast<long long>(di.markov_rank),
                         di.own_embed ? 1 : 0, di.own_lm_head ? 1 : 0,
                         static_cast<double>(di.vram_bytes) / (1024.0 * 1024.0));
            std::fprintf(stderr, "[loom_run] %s drafter window: %lld context tokens%s\n",
                         drafter_type.c_str(), static_cast<long long>(di.window_tokens),
                         di.window_unlimited ? " (unlimited)" : "");
        }
    }
    std::fprintf(stderr, "[loom_run] decode graph: nodes=%zu arena=%.2f MB ws=%.2f MB kv=%.2f MB hip_graph=%d\n",
                 engine->decode_node_count(),
                 static_cast<double>(engine->decode_arena_bytes()) / (1024.0 * 1024.0),
                 static_cast<double>(engine->decode_workspace_bytes()) / (1024.0 * 1024.0),
                 static_cast<double>(engine->kv_vram_bytes()) / (1024.0 * 1024.0),
                 engine->decode_hip_graph_eligible() ? 1 : 0);
    if (engine->has_draft() && !engine->draft_info().single_forward && engine->draft_info().arch != "dory2-loop-draft") {
        const DraftInfo& di = engine->draft_info();
        std::fprintf(stderr, "[loom_run] draft verify graphs (M=1..%lld): nodes(M=%lld)=%zu arena=%.2f MB ws=%.2f MB\n",
                     static_cast<long long>(di.block_size + 1), static_cast<long long>(di.block_size + 1),
                     engine->verify_node_count(),
                     static_cast<double>(engine->verify_arena_bytes()) / (1024.0 * 1024.0),
                     static_cast<double>(engine->verify_workspace_bytes()) / (1024.0 * 1024.0));
        std::fprintf(stderr, "[loom_run] draft block graph (M=%lld): nodes=%zu arena=%.2f MB ws=%.2f MB\n",
                     static_cast<long long>(di.block_size),
                     engine->block_node_count(),
                     static_cast<double>(engine->block_arena_bytes()) / (1024.0 * 1024.0),
                     static_cast<double>(engine->block_workspace_bytes()) / (1024.0 * 1024.0));
        if (di.fast_markov) {
            std::fprintf(stderr, "[loom_run] fast GPU markov chain: steps=%lld V=%u hip_graph=1 ws=%.1f KB\n",
                         static_cast<long long>(di.fast_markov_steps),
                         engine->model_config().vocab_size,
                         static_cast<double>(di.fast_markov_ws_bytes) / 1024.0);
        }
    }

    GenerateRequest req;
    req.prompt_ids = prompt_ids;
    req.max_new_tokens = max_new;
    req.sampler = sampler_cfg;
    req.ignore_eos = ignore_eos;
    // Keep legacy CLI contract: explicit --draft + sampling flags fails with exit code 2.
    req.draft_mode = (engine->has_draft() && !no_draft) ? DraftMode::ForceOn : DraftMode::ForceOff;
    req.prefix_cache_path = prefix_cache_path;
    req.capture_prefill_logits = !dump_logits_path.empty();

    GenerateResult res;
    if (Status st = engine->generate(req, res); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return (st.code == StatusCode::InvalidArg) ? 2 : 1;
    }

    if (!dump_logits_path.empty() && !res.prefill_logits_bf16.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(res.prefill_logits_bf16.data()),
                  static_cast<std::streamsize>(res.prefill_logits_bf16.size() * sizeof(uint16_t)));
    }
    if (!prefix_cache_path.empty()) {
        if (res.prefix_cache_disk_hit) {
            std::fprintf(stderr, "[loom_run] prefix cache HIT: %zu tokens\n", res.cached_tokens);
        }
        if (res.prefix_cache_disk_saved) {
            std::fprintf(stderr, "[loom_run] prefix cache saved: %s (%zu tokens)\n",
                         prefix_cache_path.c_str(), res.prompt_tokens);
        }
    }

    const int dc_n = std::max(0, static_cast<int>(res.generated_ids.size()) - 1);
    std::fprintf(stderr,
                 "[loom_run] prefill=%zu tok (%.1f ms, %.1f tok/s) | decode=%d tok (%.1f ms, %.2f ms/tok, %.2f tok/s) | replays=%llu/%llu\n",
                 res.prompt_tokens, res.prefill_ms,
                 res.prefill_ms > 0.0 ? (res.prompt_tokens * 1000.0 / res.prefill_ms) : 0.0,
                 dc_n, res.decode_ms,
                 dc_n > 0 ? res.decode_ms / dc_n : 0.0,
                 dc_n > 0 && res.decode_ms > 0.0 ? (dc_n * 1000.0 / res.decode_ms) : 0.0,
                 static_cast<unsigned long long>(res.prefill_replays),
                 static_cast<unsigned long long>(res.decode_replays));
    if (engine->has_expert_tier()) {
        std::fprintf(stderr, "%s\n", engine->expert_tier_summary().c_str());
    }

    if (res.used_draft) {
        std::fprintf(stderr,
                     "[loom_run] %s spec: rounds=%d proposed=%d accepted=%d (%.2f tok/round, %.1f%% acceptance)\n"
                     "[loom_run] %s phase avg: draft=%.2f ms markov=%.2f ms verify=%.2f ms ctx=%.2f ms per round\n",
                     drafter_type.c_str(),
                     res.spec_rounds, res.spec_proposed, res.spec_accepted,
                     res.spec_rounds > 0 ? static_cast<double>(res.spec_accepted) / res.spec_rounds : 0.0,
                     res.spec_proposed > 0 ? 100.0 * res.spec_accepted / res.spec_proposed : 0.0,
                     drafter_type.c_str(),
                     res.spec_rounds > 0 ? res.spec_draft_ms / res.spec_rounds : 0.0,
                     res.spec_rounds > 0 ? res.spec_markov_ms / res.spec_rounds : 0.0,
                     res.spec_rounds > 0 ? res.spec_verify_ms / res.spec_rounds : 0.0,
                     res.spec_rounds > 0 ? res.spec_ctx_ms / res.spec_rounds : 0.0);
    } else {
        std::fprintf(stderr, "[loom_run] draft=0/0 (0.0%%, 0.00 acc/rnd, 0 rnd)\n");
    }

    if (do_profile) {
        ProfileReport rep;
        if (Status st = engine->profile(res.prompt_tokens, rep); st) {
            for (const auto& sec : rep.sections) {
                const double event_sum = sec.event_sum_ms;
                const double overhead = sec.wall_ms > 0.0 ? event_sum - sec.wall_ms : 0.0;
                const char* warn = (sec.wall_ms > 0.0 && event_sum > sec.wall_ms * 1.25)
                                       ? " [event-inflated; use LOOM_PROFILE_ABLATE=1]"
                                       : "";
                std::fprintf(stderr,
                             "\n[profile %s] wall=%.3f ms | event-sum=%.3f ms (overhead=%+.3f ms) | host-views=%u%s\n",
                             sec.name.c_str(), sec.wall_ms, event_sum, overhead, sec.host_view_count, warn);
                for (const auto& e : sec.entries) {
                    if (e.host_only) {
                        std::fprintf(stderr, "  (host view, not timed) x%3u  %s\n",
                                     e.count, e.label.c_str());
                        continue;
                    }
                    std::fprintf(stderr, "  %6.3f ms (%5.1f%% events) x%3u (avg %6.2f us)  %s\n",
                                 e.total_ms, event_sum > 0.0 ? 100.0 * e.total_ms / event_sum : 0.0,
                                 e.count, e.count > 0 ? e.total_ms * 1000.0 / e.count : 0.0,
                                 e.label.c_str());
                }
            }
        }
    }

    std::printf("GENERATED_IDS:");
    for (size_t i = 0; i < res.generated_ids.size(); ++i) {
        std::printf("%s%d", (i == 0 ? " " : ","), res.generated_ids[i]);
    }
    std::printf("\n");
    if (engine->has_tokenizer()) {
        std::string gen_text;
        if (Status st = engine->tokenizer().decode(res.generated_ids, gen_text, true); st) {
            std::printf("GENERATED_TEXT:");
            std::fwrite(gen_text.data(), 1, gen_text.size(), stdout);
            std::printf("\n");
        } else {
            std::fprintf(stderr, "[loom_run] decode failed: %s\n", st.message.c_str());
        }
    }
    return 0;
}
