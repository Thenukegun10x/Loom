#include "loom/opset.hpp"

#include <algorithm>

namespace loom {

std::string OpSchema::qualified_name() const {
    return domain + "." + name + "@v" + std::to_string(since_version);
}

Status OpSchema::resolve_attrs(const AttrMap& raw, AttrMap& out) const {
    out = AttrMap{};
    // Validate provided attributes and fill defaults.
    for (const auto& [k, v] : raw.items()) {
        bool found = false;
        for (const AttrSpec& spec : attrs) {
            if (spec.name == k) {
                found = true;
                if (attr_value_kind(v) != spec.kind) {
                    return Status::error(StatusCode::VerifyFailed,
                                         qualified_name() + ": attribute '" + k + "' has wrong type");
                }
                out.set(k, v);
                break;
            }
        }
        if (!found) {
            return Status::error(StatusCode::VerifyFailed,
                                 qualified_name() + ": unknown attribute '" + k + "'");
        }
    }

    for (const AttrSpec& spec : attrs) {
        if (!out.contains(spec.name)) {
            if (spec.required) {
                return Status::error(StatusCode::VerifyFailed,
                                     qualified_name() + ": missing required attribute '" + spec.name + "'");
            }
            if (spec.has_default) {
                out.set(spec.name, spec.default_value);
            }
        }
    }
    return Status::ok();
}

Status OpSchema::validate_call(const OpCallView& call) const {
    const uint32_t nin = static_cast<uint32_t>(call.inputs.size());
    if (nin < min_inputs || nin > max_inputs) {
        return Status::error(StatusCode::VerifyFailed,
                             qualified_name() + ": expected " + std::to_string(min_inputs) +
                             ".." + std::to_string(max_inputs) + " inputs, got " + std::to_string(nin));
    }

    for (uint32_t i = 0; i < nin; ++i) {
        const TensorDesc& d = call.inputs[i];
        if (!d.is_valid()) {
            return Status::error(StatusCode::VerifyFailed,
                                 qualified_name() + ": input[" + std::to_string(i) + "] is invalid");
        }
        if (i < inputs.size()) {
            const uint32_t bit = dtype_bit(d.dtype);
            if ((inputs[i].allowed_dtypes & bit) == 0u) {
                return Status::error(StatusCode::VerifyFailed,
                                     qualified_name() + ": input '" + inputs[i].name +
                                     "' rejects dtype " + std::string(dtype_name(d.dtype)));
            }
        }
    }

    if (!call.explicit_outputs.empty()) {
        const uint32_t nout = static_cast<uint32_t>(call.explicit_outputs.size());
        if (nout < min_outputs || nout > max_outputs) {
            return Status::error(StatusCode::VerifyFailed,
                                 qualified_name() + ": expected " + std::to_string(min_outputs) +
                                 ".." + std::to_string(max_outputs) + " outputs, got " + std::to_string(nout));
        }
        for (uint32_t i = 0; i < nout; ++i) {
            const TensorDesc& d = call.explicit_outputs[i];
            if (!d.is_valid()) {
                return Status::error(StatusCode::VerifyFailed,
                                     qualified_name() + ": output[" + std::to_string(i) + "] is invalid");
            }
            if (i < outputs.size()) {
                const uint32_t bit = dtype_bit(d.dtype);
                if ((outputs[i].allowed_dtypes & bit) == 0u) {
                    return Status::error(StatusCode::VerifyFailed,
                                         qualified_name() + ": output '" + outputs[i].name +
                                         "' rejects dtype " + std::string(dtype_name(d.dtype)));
                }
            }
        }
    }

    if (verify) {
        return verify(call);
    }
    return Status::ok();
}

Status OpsetRegistry::register_op(OpSchema schema, OpId* out_id) {
    if (schema.domain.empty() || schema.name.empty() || schema.since_version == 0) {
        return Status::error(StatusCode::InvalidArg, "op domain, name, and since_version >= 1 are required");
    }
    if (schema.max_inputs < schema.min_inputs || schema.max_outputs < schema.min_outputs) {
        return Status::error(StatusCode::InvalidArg, schema.qualified_name() + ": invalid input/output arity");
    }

    const std::string key = schema.domain + "." + schema.name;
    auto& versions = by_name_[key];
    for (size_t idx : versions) {
        if (schemas_[idx].since_version == schema.since_version) {
            return Status::error(StatusCode::InvalidArg,
                                 "op already registered (opsets are immutable): " + schema.qualified_name());
        }
    }

    const OpId id = next_id_++;
    schema.id = id;
    const size_t new_idx = schemas_.size();
    const uint32_t ver = schema.since_version;
    const std::string domain = schema.domain;
    schemas_.push_back(std::move(schema));
    by_id_[id] = new_idx;
    versions.push_back(new_idx);
    std::sort(versions.begin(), versions.end(), [&](size_t a, size_t b) {
        return schemas_[a].since_version < schemas_[b].since_version;
    });

    auto& latest = latest_domain_version_[domain];
    latest = std::max(latest, ver);

    if (out_id) *out_id = id;
    return Status::ok();
}

const OpSchema* OpsetRegistry::resolve(std::string_view domain, std::string_view name,
                                       uint32_t target_version) const {
    std::string key;
    key.reserve(domain.size() + 1 + name.size());
    key.append(domain);
    key.push_back('.');
    key.append(name);

    const auto it = by_name_.find(key);
    if (it == by_name_.end()) return nullptr;

    const auto& versions = it->second;
    if (target_version == 0) {
        return versions.empty() ? nullptr : &schemas_[versions.back()];
    }

    const OpSchema* best = nullptr;
    for (size_t idx : versions) {
        const OpSchema& s = schemas_[idx];
        if (s.since_version <= target_version) {
            best = &s;
        } else {
            break;
        }
    }
    return best;
}

const OpSchema* OpsetRegistry::find_by_id(OpId id) const {
    const auto it = by_id_.find(id);
    return it == by_id_.end() ? nullptr : &schemas_[it->second];
}

uint32_t OpsetRegistry::latest_version(std::string_view domain) const {
    const auto it = latest_domain_version_.find(std::string(domain));
    return it == latest_domain_version_.end() ? 0u : it->second;
}

} // namespace loom
