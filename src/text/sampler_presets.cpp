#include "loom/sampler_presets.hpp"

#include <cctype>
#include <string>

namespace loom {

namespace {

std::string to_lower_copy(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

SamplerConfig make_cfg(double temperature, double top_p, int32_t top_k = 0,
                       double min_p = 0.0, double repetition_penalty = 1.0) {
    SamplerConfig cfg;
    cfg.temperature = temperature;
    cfg.top_p = top_p;
    cfg.top_k = top_k;
    cfg.min_p = min_p;
    cfg.repetition_penalty = repetition_penalty;
    return cfg;
}

const SamplingPreset* match_substring(const std::vector<SamplingPreset>& reg, std::string_view haystack_lower) {
    if (haystack_lower.empty()) return nullptr;
    for (const SamplingPreset& preset : reg) {
        for (std::string_view tok : preset.match_tokens) {
            if (haystack_lower.find(tok) != std::string_view::npos) {
                return &preset;
            }
        }
    }
    return nullptr;
}

} // namespace

const std::vector<SamplingPreset>& sampler_preset_registry() {
    // Ordered from more specific to more general family substrings.
    static const std::vector<SamplingPreset> kRegistry = {
        {
            "muse-glimmer",
            "Meta Superintelligence Labs",
            "generation_config.json / GETTING_STARTED.md",
            {"muse-glimmer", "muse_glimmer", "muse-glimmer-1.5", "muse-glimmer-1_5"},
            make_cfg(/*temperature=*/1.0, /*top_p=*/0.95, /*top_k=*/64, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            false,
            SamplerConfig{},
        },
        {
            "minicpm5",
            "OpenBMB",
            "generation_config.json",
            {"minicpm5", "minicpm-5", "minicpm5_moe"},
            make_cfg(/*temperature=*/1.0, /*top_p=*/0.95, /*top_k=*/0, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            false,
            SamplerConfig{},
        },
        {
            "dory2",
            "NVIDIA Nemotron Labs",
            "generation_config.json / Dory2.0-4B model card",
            {"dory2.0", "dory2", "dory-2"},
            make_cfg(/*temperature=*/1.0, /*top_p=*/0.95, /*top_k=*/0, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            false,
            SamplerConfig{},
        },
        {
            "zaya",
            "Zyphra",
            "ZAYA1.5-8B-Diffusion model card",
            {"zaya1.5", "zaya-1.5", "zaya1", "zaya"},
            make_cfg(/*temperature=*/0.6, /*top_p=*/0.95, /*top_k=*/0, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            false,
            SamplerConfig{},
        },
        {
            "qwen3",
            "Alibaba Qwen",
            "Qwen3 model card (thinking/non-thinking)",
            {"qwen3", "qwen-3", "qwen3_moe"},
            make_cfg(/*temperature=*/0.6, /*top_p=*/0.95, /*top_k=*/20, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            true,
            make_cfg(/*temperature=*/0.7, /*top_p=*/0.8, /*top_k=*/20, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
        },
        {
            "qwen2.5",
            "Alibaba Qwen",
            "generation_config.json",
            {"qwen2.5", "qwen2_5", "qwen25", "qwen-2.5"},
            make_cfg(/*temperature=*/0.7, /*top_p=*/0.8, /*top_k=*/20, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            false,
            SamplerConfig{},
        },
        {
            "deepseek-r1",
            "DeepSeek",
            "DeepSeek-R1 model card",
            {"deepseek-r1", "deepseek_r1"},
            make_cfg(/*temperature=*/0.6, /*top_p=*/0.95, /*top_k=*/0, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            false,
            SamplerConfig{},
        },
        {
            "gemma-3",
            "Google",
            "Gemma 3 guide",
            {"gemma-3", "gemma_3", "gemma3"},
            make_cfg(/*temperature=*/1.0, /*top_p=*/0.95, /*top_k=*/64, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            false,
            SamplerConfig{},
        },
        {
            "llama-3",
            "Meta",
            "Llama 3.x reference defaults",
            {"llama-3.1", "llama3.1", "llama-3.2", "llama3.2", "llama-3.3", "llama3.3", "llama-3", "llama3"},
            make_cfg(/*temperature=*/0.6, /*top_p=*/0.9, /*top_k=*/0, /*min_p=*/0.0, /*repetition_penalty=*/1.0),
            false,
            SamplerConfig{},
        },
    };
    return kRegistry;
}

SamplerConfig fallback_sampling_config() {
    return make_cfg(/*temperature=*/0.7, /*top_p=*/0.95, /*top_k=*/0, /*min_p=*/0.0, /*repetition_penalty=*/1.0);
}

SamplerConfig select_preset_config(const SamplingPreset& preset, int enable_thinking) {
    if (enable_thinking == 0 && preset.has_non_thinking) {
        return preset.non_thinking_cfg;
    }
    return preset.default_cfg;
}

const SamplingPreset* find_sampling_preset_by_name(std::string_view preset_name) {
    const std::string want = to_lower_copy(preset_name);
    for (const SamplingPreset& preset : sampler_preset_registry()) {
        if (preset.name == want) return &preset;
    }
    return nullptr;
}

SamplingPresetLookup lookup_sampling_preset(std::string_view model_name,
                                            std::string_view model_arch,
                                            int enable_thinking) {
    const auto& reg = sampler_preset_registry();
    const SamplingPreset* hit = match_substring(reg, to_lower_copy(model_name));
    if (!hit) hit = match_substring(reg, to_lower_copy(model_arch));

    SamplingPresetLookup out;
    if (hit) {
        out.matched = true;
        out.preset = hit;
        out.config = select_preset_config(*hit, enable_thinking);
    } else {
        out.matched = false;
        out.preset = nullptr;
        out.config = fallback_sampling_config();
    }
    return out;
}

} // namespace loom
