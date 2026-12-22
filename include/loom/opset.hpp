#pragma once

#include "loom/types.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace loom {

using OpId = uint32_t;
constexpr OpId kInvalidOpId = 0u;

enum class OpFlags : uint32_t {
    None = 0,
    Pure = 1u << 0,
    HipGraphSafe = 1u << 1,
    DataDependentTail = 1u << 2, // Reserved for MoE overflow metadata.
    ViewAlias = 1u << 3,         // May alias input->output with matching byte_size across reshapes.
};

inline OpFlags operator|(OpFlags a, OpFlags b) {
    return static_cast<OpFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

inline bool has_flag(OpFlags value, OpFlags flag) {
    return (static_cast<uint32_t>(value) & static_cast<uint32_t>(flag)) != 0u;
}

struct SlotSpec {
    std::string name;
    uint32_t allowed_dtypes = kAllDenseDTypes;
    bool optional = false;
    bool mutates = false; // In-place mutation of caller-owned buffer (orders RAW/WAW in scheduler).
};

struct AttrSpec {
    std::string name;
    AttrKind kind = AttrKind::I64;
    bool required = false;
    bool has_default = false;
    AttrValue default_value{};
};

struct AliasHint {
    uint32_t input_slot = 0;
    uint32_t output_slot = 0;
};

struct OpCallView {
    const std::vector<TensorDesc>& inputs;
    const AttrMap& attrs;
    const std::vector<TensorDesc>& explicit_outputs; // May be empty for inference.
};

using VerifyFn = std::function<Status(const OpCallView&)>;
using InferFn = std::function<Status(const OpCallView&, std::vector<TensorDesc>& out_descs)>;

struct OpSchema {
    OpId id = kInvalidOpId;
    std::string domain = "core";
    std::string name;
    uint32_t since_version = 1u;
    uint32_t min_inputs = 0;
    uint32_t max_inputs = 0;
    uint32_t min_outputs = 1;
    uint32_t max_outputs = 1;
    std::vector<SlotSpec> inputs;
    std::vector<SlotSpec> outputs;
    std::vector<AttrSpec> attrs;
    std::vector<AliasHint> aliasing_hints;
    OpFlags flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    VerifyFn verify;
    InferFn infer_outputs;

    std::string qualified_name() const;
    Status validate_call(const OpCallView& call) const;
    Status resolve_attrs(const AttrMap& raw, AttrMap& out) const;
};

class OpsetRegistry {
public:
    OpsetRegistry() = default;

    // Registers an immutable (domain, name, since_version) schema.
    // Re-registering the exact same key is rejected to preserve old opsets.
    Status register_op(OpSchema schema, OpId* out_id = nullptr);

    // Resolves the highest since_version <= target_version for (domain, name).
    // Passing target_version == 0 selects the latest registered version.
    const OpSchema* resolve(std::string_view domain, std::string_view name,
                            uint32_t target_version = 0) const;

    const OpSchema* find_by_id(OpId id) const;
    uint32_t latest_version(std::string_view domain) const;

    size_t size() const { return schemas_.size(); }
    const std::vector<OpSchema>& all() const { return schemas_; }

private:
    std::vector<OpSchema> schemas_;
    // Key: "domain.name" -> list of schema indices sorted by since_version ascending.
    std::unordered_map<std::string, std::vector<size_t>> by_name_;
    std::unordered_map<OpId, size_t> by_id_;
    std::unordered_map<std::string, uint32_t> latest_domain_version_;
    OpId next_id_ = 1u;
};

// Registers the starter dense-first core@v1 opset:
// copy, cast, add, mul, silu_mul, rmsnorm, linear, rope, sdpa.
Status register_core_opset_v1(OpsetRegistry& registry);

// Additive core@v2 opset (leaves core@v1 untouched):
// adds zero-copy reshape view op.
Status register_core_opset_v2(OpsetRegistry& registry);

} // namespace loom
