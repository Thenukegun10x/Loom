#include "loom/graph.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace loom {

namespace {

std::string format_tensor_type(const TensorDesc& d) {
    std::ostringstream oss;
    oss << dtype_name(d.dtype) << '[';
    for (uint32_t i = 0; i < d.rank; ++i) {
        if (i > 0) oss << ", ";
        oss << d.dims[i];
    }
    oss << ']';
    return oss.str();
}

std::string format_attrs(const AttrMap& attrs) {
    const std::string key = attrs.canonical_key();
    if (key.empty()) return {};
    return " {" + key + "}";
}

std::string format_slot(const BufferSlot& slot) {
    std::ostringstream oss;
    if (slot.kind == SlotKind::ExternalInput) {
        oss << "ext_in[" << slot.index << ']';
    } else if (slot.kind == SlotKind::ExternalOutput) {
        oss << "ext_out[" << slot.index << ']';
    } else {
        oss << "arena+" << slot.offset;
    }
    return oss.str();
}

} // namespace

std::string Graph::dump() const {
    std::ostringstream oss;
    oss << "graph @" << domain << "(opset=v" << opset_version << ") {\n";

    oss << "  inputs:\n";
    for (uint32_t tid : input_ids) {
        const TensorInfo* info = tensor(tid);
        if (!info) continue;
        oss << "    %" << tid << ": " << format_tensor_type(info->desc);
        if (!info->name.empty()) oss << "  // " << info->name;
        oss << '\n';
    }

    oss << "  body:\n";
    for (const GraphNode& n : nodes) {
        oss << "    ";
        for (size_t i = 0; i < n.outputs.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << '%' << n.outputs[i];
        }
        oss << " = " << n.qualified_name << '(';
        for (size_t i = 0; i < n.inputs.size(); ++i) {
            if (i > 0) oss << ", ";
            if (n.inputs[i] == kInvalidId) {
                oss << "none";
            } else {
                oss << '%' << n.inputs[i];
            }
        }
        oss << ')' << format_attrs(n.attrs) << " -> ";
        if (n.outputs.empty()) {
            oss << "()";
        } else {
            for (size_t i = 0; i < n.outputs.size(); ++i) {
                if (i > 0) oss << ", ";
                const TensorInfo* out_info = tensor(n.outputs[i]);
                oss << (out_info ? format_tensor_type(out_info->desc) : std::string("?"));
            }
        }
        if (!has_flag(n.flags, OpFlags::Pure)) oss << " [side_effect]";
        oss << '\n';
    }

    oss << "  outputs:\n    return ";
    for (size_t i = 0; i < output_ids.size(); ++i) {
        if (i > 0) oss << ", ";
        const uint32_t tid = output_ids[i];
        const TensorInfo* info = tensor(tid);
        oss << '%' << tid;
        if (info && !info->name.empty()) oss << " /* " << info->name << " */";
    }
    oss << "\n}\n";
    return oss.str();
}

std::string Executable::dump() const {
    std::ostringstream oss;
    oss << "exec(arch=" << target_arch_
        << ", device=" << (device_ == DeviceType::Hip ? "hip" : "cpu")
        << ", nodes=" << nodes_.size()
        << ", arena=" << plan_.total_arena_bytes << "B"
        << ", workspace=" << plan_.max_workspace_bytes << "B"
        << ", hip_graph=" << (hip_graph_captured() ? "captured" : (hip_graph_eligible_ ? "eligible" : "no"))
        << ") {\n";

    if (!plan_.intervals.empty()) {
        std::vector<TensorInterval> ivs = plan_.intervals;
        std::sort(ivs.begin(), ivs.end(), [](const TensorInterval& a, const TensorInterval& b) {
            if (a.def_step != b.def_step) return a.def_step < b.def_step;
            return a.tensor_id < b.tensor_id;
        });
        oss << "  arena:\n";
        for (const TensorInterval& iv : ivs) {
            oss << "    %" << iv.tensor_id
                << " [" << iv.def_step << ".." << iv.last_use_step << "]"
                << " offset=" << iv.offset
                << " size=" << iv.byte_size << "B"
                << " align=" << iv.alignment << "B";
            if (iv.alias_of != kInvalidId) {
                oss << " (alias %" << iv.alias_of << ')';
            }
            oss << '\n';
        }
    }

    oss << "  schedule:\n";
    for (size_t step = 0; step < nodes_.size(); ++step) {
        const CompiledNode& cn = nodes_[step];
        oss << "    #" << step << " (n" << cn.orig_node_index << ") "
            << cn.qualified_name << " [";
        if (cn.kernel) {
            oss << backend_name(cn.kernel->backend) << ':' << cn.kernel->variant_id;
        } else {
            oss << "unbound";
        }
        oss << "] (";
        for (size_t i = 0; i < cn.input_ids.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << '%' << cn.input_ids[i] << '=' << format_slot(cn.buffer_slots[i]);
        }
        oss << ") -> (";
        const size_t out_base = cn.input_ids.size();
        for (size_t i = 0; i < cn.output_ids.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << '%' << cn.output_ids[i] << '=' << format_slot(cn.buffer_slots[out_base + i]);
        }
        oss << ')' << format_attrs(cn.attrs);
        if (cn.workspace_bytes > 0) oss << " ws=" << cn.workspace_bytes << 'B';
        oss << '\n';
    }

    oss << "}\n";
    return oss.str();
}

} // namespace loom
