#include "loom/graph.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

namespace loom {

namespace {

size_t effective_align(const TensorDesc& d, size_t min_align) {
    const size_t a = d.align_bytes == 0 ? kDefaultAlignment : static_cast<size_t>(d.align_bytes);
    return std::max(a, std::max<size_t>(1, min_align));
}

bool intervals_overlap(uint32_t a_start, uint32_t a_end, uint32_t b_start, uint32_t b_end) {
    // Inclusive step intervals: tensors live at step s cannot share bytes.
    return !(a_end < b_start || b_end < a_start);
}

uint32_t find_root(const std::vector<uint32_t>& alias_parent, uint32_t id) {
    while (alias_parent[id] != id) {
        id = alias_parent[id];
    }
    return id;
}

} // namespace

Status build_arena_plan(const Graph& graph,
                        const OpsetRegistry& opset,
                        const std::vector<uint32_t>& topo_order,
                        const std::vector<size_t>& node_workspace_bytes,
                        size_t min_alignment,
                        ArenaPlan& out_plan) {
    out_plan = ArenaPlan{};
    const size_t num_tensors = graph.tensors.size();
    out_plan.tensor_offsets.assign(num_tensors, ArenaPlan::kNoOffset);

    if (min_alignment == 0) min_alignment = kDefaultAlignment;

    std::vector<uint32_t> def_step(num_tensors, UINT32_MAX);
    std::vector<uint32_t> last_use_step(num_tensors, 0);
    std::vector<uint8_t> has_use(num_tensors, 0);

    for (uint32_t step = 0; step < static_cast<uint32_t>(topo_order.size()); ++step) {
        const uint32_t node_idx = topo_order[step];
        if (node_idx >= graph.nodes.size()) {
            return Status::error(StatusCode::GraphError, "topo_order contains invalid node index");
        }
        if (node_idx < node_workspace_bytes.size()) {
            out_plan.max_workspace_bytes = std::max(out_plan.max_workspace_bytes, node_workspace_bytes[node_idx]);
        }

        const GraphNode& node = graph.nodes[node_idx];
        for (uint32_t tid : node.inputs) {
            if (tid == kInvalidId) continue;
            if (tid >= num_tensors) return Status::error(StatusCode::GraphError, "invalid input tensor id");
            if (!has_use[tid] || step > last_use_step[tid]) {
                last_use_step[tid] = step;
                has_use[tid] = 1;
            }
        }
        for (uint32_t tid : node.outputs) {
            if (tid >= num_tensors) return Status::error(StatusCode::GraphError, "invalid output tensor id");
            if (def_step[tid] == UINT32_MAX) {
                def_step[tid] = step;
                if (!has_use[tid]) {
                    last_use_step[tid] = step;
                }
            }
        }
    }

    // Track in-place alias chains over intermediate tensors only.
    std::vector<uint32_t> alias_parent(num_tensors);
    std::iota(alias_parent.begin(), alias_parent.end(), 0u);
    std::vector<uint32_t> root_end(num_tensors, 0);
    for (uint32_t tid = 0; tid < static_cast<uint32_t>(num_tensors); ++tid) {
        root_end[tid] = last_use_step[tid];
    }

    for (uint32_t step = 0; step < static_cast<uint32_t>(topo_order.size()); ++step) {
        const GraphNode& node = graph.nodes[topo_order[step]];
        const OpSchema* schema = opset.find_by_id(node.op_id);
        if (!schema || schema->aliasing_hints.empty()) continue;

        for (const AliasHint& hint : schema->aliasing_hints) {
            if (hint.input_slot >= node.inputs.size() || hint.output_slot >= node.outputs.size()) continue;
            const uint32_t in_id = node.inputs[hint.input_slot];
            const uint32_t out_id = node.outputs[hint.output_slot];
            if (in_id == kInvalidId || out_id == kInvalidId) continue;

            const TensorInfo& in_info = graph.tensors[in_id];
            const TensorInfo& out_info = graph.tensors[out_id];
            if (in_info.is_external_input || in_info.is_external_output) continue;
            if (out_info.is_external_input || out_info.is_external_output) continue;
            if (def_step[in_id] == UINT32_MAX || def_step[out_id] != step) continue;

            const uint32_t in_root = find_root(alias_parent, in_id);
            const uint32_t out_root = find_root(alias_parent, out_id);
            if (in_root == out_root || alias_parent[out_id] != out_id) continue;

            // Safe only if the input dies exactly at this step and shapes/dtypes/bytes match.
            if (root_end[in_root] != step) continue;
            size_t in_bytes = 0, out_bytes = 0;
            if (!in_info.desc.byte_size(in_bytes) || !out_info.desc.byte_size(out_bytes)) continue;
            const bool view_ok = has_flag(node.flags, OpFlags::ViewAlias) &&
                                 in_info.desc.dtype == out_info.desc.dtype;
            if (in_bytes != out_bytes || (!view_ok && !in_info.desc.same_shape_and_dtype(out_info.desc))) continue;

            // Guard against aliasing a tensor whose other consumers are still live.
            alias_parent[out_id] = in_root;
            root_end[in_root] = std::max(root_end[in_root], root_end[out_id]);
        }
    }

    // Build packing items for alias roots of intermediate tensors.
    struct RootItem {
        uint32_t root_id;
        uint32_t def;
        uint32_t last_use;
        size_t bytes;
        size_t align;
    };

    std::vector<RootItem> roots;
    std::vector<size_t> root_align(num_tensors, min_alignment);
    for (uint32_t tid = 0; tid < static_cast<uint32_t>(num_tensors); ++tid) {
        const TensorInfo& t = graph.tensors[tid];
        if (t.is_external_input || t.is_external_output) continue;
        if (def_step[tid] == UINT32_MAX) continue;
        const uint32_t r = find_root(alias_parent, tid);
        root_align[r] = std::max(root_align[r], effective_align(t.desc, min_alignment));
    }

    for (uint32_t tid = 0; tid < static_cast<uint32_t>(num_tensors); ++tid) {
        const TensorInfo& t = graph.tensors[tid];
        if (t.is_external_input || t.is_external_output) continue;
        if (def_step[tid] == UINT32_MAX) continue;
        if (alias_parent[tid] != tid) continue;
        size_t bytes = 0;
        Status st = t.desc.byte_size(bytes);
        if (!st) return st;
        roots.push_back(RootItem{tid, def_step[tid], root_end[tid], bytes, root_align[tid]});
    }

    // Deterministic largest-first greedy interval packing.
    std::sort(roots.begin(), roots.end(), [](const RootItem& a, const RootItem& b) {
        if (a.bytes != b.bytes) return a.bytes > b.bytes;
        if (a.def != b.def) return a.def < b.def;
        return a.root_id < b.root_id;
    });

    struct Placed {
        uint32_t def;
        uint32_t last_use;
        size_t start;
        size_t end;
    };
    std::vector<Placed> placed;
    placed.reserve(roots.size());

    size_t max_end = 0;
    for (const RootItem& item : roots) {
        // Collect live overlapping segments sorted by start offset.
        std::vector<std::pair<size_t, size_t>> busy;
        for (const Placed& p : placed) {
            if (intervals_overlap(item.def, item.last_use, p.def, p.last_use)) {
                busy.emplace_back(p.start, p.end);
            }
        }
        std::sort(busy.begin(), busy.end());

        size_t candidate = 0;
        for (const auto& [b_start, b_end] : busy) {
            candidate = align_up(candidate, item.align);
            if (candidate + item.bytes <= b_start) {
                break;
            }
            candidate = std::max(candidate, b_end);
        }
        candidate = align_up(candidate, item.align);
        const size_t end = candidate + item.bytes;

        out_plan.tensor_offsets[item.root_id] = candidate;
        placed.push_back(Placed{item.def, item.last_use, candidate, end});
        max_end = std::max(max_end, end);
    }

    // Propagate root offsets to aliased tensors and record intervals.
    for (uint32_t tid = 0; tid < static_cast<uint32_t>(num_tensors); ++tid) {
        const TensorInfo& t = graph.tensors[tid];
        if (t.is_external_input || t.is_external_output) continue;
        if (def_step[tid] == UINT32_MAX) continue;
        const uint32_t root = find_root(alias_parent, tid);
        out_plan.tensor_offsets[tid] = out_plan.tensor_offsets[root];

        size_t bytes = 0;
        Status st = t.desc.byte_size(bytes);
        if (!st) return st;

        TensorInterval iv;
        iv.tensor_id = tid;
        iv.def_step = def_step[tid];
        iv.last_use_step = last_use_step[tid];
        iv.byte_size = bytes;
        iv.alignment = root_align[root];
        iv.offset = out_plan.tensor_offsets[root];
        iv.alias_of = (root == tid) ? kInvalidId : root;
        out_plan.intervals.push_back(iv);
    }

    out_plan.total_arena_bytes = align_up(max_end, min_alignment);
    return verify_arena_plan(out_plan);
}

Status verify_arena_plan(const ArenaPlan& plan) {
    // Check bounds and alignment.
    for (const TensorInterval& iv : plan.intervals) {
        if (iv.alignment > 1 && (iv.offset % iv.alignment) != 0) {
            return Status::error(StatusCode::Internal,
                                 "arena interval misaligned for tensor " + std::to_string(iv.tensor_id));
        }
        if (iv.offset > plan.total_arena_bytes ||
            iv.byte_size > plan.total_arena_bytes - iv.offset) {
            return Status::error(StatusCode::Internal,
                                 "arena interval out of bounds for tensor " + std::to_string(iv.tensor_id));
        }
    }

    // Check zero byte overlap for simultaneously live tensors from distinct alias groups.
    for (size_t i = 0; i < plan.intervals.size(); ++i) {
        const TensorInterval& a = plan.intervals[i];
        const uint32_t a_root = (a.alias_of == kInvalidId) ? a.tensor_id : a.alias_of;
        for (size_t j = i + 1; j < plan.intervals.size(); ++j) {
            const TensorInterval& b = plan.intervals[j];
            const uint32_t b_root = (b.alias_of == kInvalidId) ? b.tensor_id : b.alias_of;
            if (a_root == b_root) continue;
            if (!intervals_overlap(a.def_step, a.last_use_step, b.def_step, b.last_use_step)) continue;
            const size_t a_end = a.offset + a.byte_size;
            const size_t b_end = b.offset + b.byte_size;
            if (!(a_end <= b.offset || b_end <= a.offset)) {
                return Status::error(StatusCode::Internal,
                                     "arena overlap between tensors " + std::to_string(a.tensor_id) +
                                     " and " + std::to_string(b.tensor_id));
            }
        }
    }
    return Status::ok();
}

} // namespace loom
