#pragma once

#include "loom/sampler.hpp"

#include <string_view>
#include <vector>

namespace loom {

// Vendor-recommended default sampling configuration for a model family.
struct SamplingPreset {
    std::string_view name;             // Canonical preset id (e.g. "minicpm5", "qwen3")
    std::string_view vendor;           // Vendor / publisher name
    std::string_view source;           // Source of recommendation (e.g. "generation_config.json")
    std::vector<std::string_view> match_tokens; // Lowercase substrings matched against model_id / arch
    SamplerConfig default_cfg{};       // Default (and thinking-mode) sampling settings
    bool has_non_thinking = false;     // True when vendor specifies separate non-thinking defaults
    SamplerConfig non_thinking_cfg{};  // Used when enable_thinking == 0
};

struct SamplingPresetLookup {
    bool matched = false;
    const SamplingPreset* preset = nullptr;
    SamplerConfig config{};            // Active config (matched preset or safe fallback)
};

// Returns the built-in registry of vendor-recommended sampling presets.
const std::vector<SamplingPreset>& sampler_preset_registry();

// Safe fallback used when --default-sampling is requested for an unrecognized model.
SamplerConfig fallback_sampling_config();

// Picks the active SamplerConfig for a preset (respecting enable_thinking == 0 when defined).
SamplerConfig select_preset_config(const SamplingPreset& preset, int enable_thinking = -1);

// Looks up a preset by exact canonical name (case-insensitive). Returns nullptr if absent.
const SamplingPreset* find_sampling_preset_by_name(std::string_view preset_name);

// Matches model_name first (case-insensitive substring), then model_arch.
// When unmatched, returns matched=false, preset=nullptr, and config=fallback_sampling_config().
SamplingPresetLookup lookup_sampling_preset(std::string_view model_name,
                                            std::string_view model_arch = "",
                                            int enable_thinking = -1);

} // namespace loom
