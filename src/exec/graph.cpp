#include "loom/graph.hpp"

#include <queue>
#include <unordered_set>

namespace loom {

const TensorInfo* Graph::tensor(uint32_t id) const {
    if (id >= tensors.size()) return nullptr;
    return &tensors[id];
}

Status Graph::validate(const OpsetRegistry& opset) const {
    if (opset_version == 0) {
        return Status::error(StatusCode::GraphError, "graph opset_version must be >= 1");
    }

    std::vector<uint8_t> defined(tensors.size(), 0);
    for (uint32_t tid : input_ids) {
        const TensorInfo* info = tensor(tid);
        if (!info || !info->desc.is_valid() || !info->is_external_input) {
            return Status::error(StatusCode::GraphError, "graph contains invalid external input");
        }
        defined[tid] = 1;
    }

    std::vector<uint32_t> producer(tensors.size(), kInvalidId);
    for (uint32_t ni = 0; ni < static_cast<uint32_t>(nodes.size()); ++ni) {
        const GraphNode& n = nodes[ni];
        const OpSchema* schema = opset.resolve(n.domain, n.op_name, opset_version);
        if (!schema) {
            return Status::error(StatusCode::NotFound,
                                 "op not found in opset v" + std::to_string(opset_version) +
                                 ": " + n.domain + "." + n.op_name);
        }
        if (schema->id != n.op_id) {
            return Status::error(StatusCode::GraphError,
                                 "node op_id mismatch for " + n.qualified_name);
        }

        std::vector<TensorDesc> in_descs;
        in_descs.reserve(n.inputs.size());
        for (uint32_t tid : n.inputs) {
            if (tid == kInvalidId) continue;
            const TensorInfo* info = tensor(tid);
            if (!info) {
                return Status::error(StatusCode::GraphError, "node references unknown input tensor");
            }
            in_descs.push_back(info->desc);
        }

        std::vector<TensorDesc> out_descs;
        out_descs.reserve(n.outputs.size());
        for (uint32_t tid : n.outputs) {
            const TensorInfo* info = tensor(tid);
            if (!info) {
                return Status::error(StatusCode::GraphError, "node references unknown output tensor");
            }
            if (producer[tid] != kInvalidId || info->is_external_input) {
                return Status::error(StatusCode::GraphError, "tensor has multiple definitions (not SSA)");
            }
            producer[tid] = ni;
            defined[tid] = 1;
            out_descs.push_back(info->desc);
        }

        AttrMap resolved;
        if (Status st = schema->resolve_attrs(n.attrs, resolved); !st) return st;
        if (Status st = schema->validate_call(OpCallView{in_descs, resolved, out_descs}); !st) return st;
    }

    for (uint32_t tid : output_ids) {
        const TensorInfo* info = tensor(tid);
        if (!info || !defined[tid]) {
            return Status::error(StatusCode::GraphError, "graph output is undefined");
        }
    }

    // Cycle check via Kahn's algorithm.
    std::vector<uint32_t> indeg(nodes.size(), 0);
    std::vector<std::vector<uint32_t>> adj(nodes.size());
    for (uint32_t ni = 0; ni < static_cast<uint32_t>(nodes.size()); ++ni) {
        std::unordered_set<uint32_t> seen_pred;
        for (uint32_t tid : nodes[ni].inputs) {
            if (tid == kInvalidId) continue;
            const uint32_t p = producer[tid];
            if (p != kInvalidId && seen_pred.insert(p).second) {
                adj[p].push_back(ni);
                indeg[ni]++;
            }
        }
    }

    std::queue<uint32_t> q;
    for (uint32_t ni = 0; ni < static_cast<uint32_t>(nodes.size()); ++ni) {
        if (indeg[ni] == 0) q.push(ni);
    }
    size_t visited = 0;
    while (!q.empty()) {
        const uint32_t u = q.front();
        q.pop();
        ++visited;
        for (uint32_t v : adj[u]) {
            if (--indeg[v] == 0) q.push(v);
        }
    }
    if (visited != nodes.size()) {
        return Status::error(StatusCode::GraphError, "graph contains a cycle");
    }

    return Status::ok();
}

GraphBuilder::GraphBuilder(const OpsetRegistry& opset, std::string domain, uint32_t opset_version)
    : opset_(opset), default_domain_(std::move(domain)), opset_version_(opset_version) {}

Status GraphBuilder::add_input(std::string name, const TensorDesc& desc, uint32_t& out_tensor_id) {
    if (!desc.is_valid()) {
        return Status::error(StatusCode::InvalidArg, "invalid input TensorDesc");
    }
    TensorInfo info;
    info.id = static_cast<uint32_t>(tensors_.size());
    info.name = std::move(name);
    info.desc = desc;
    if (info.desc.layout == LayoutKind::DenseContiguous) {
        info.desc.fill_contiguous_strides();
    }
    if (info.desc.align_bytes == 0) {
        info.desc.align_bytes = static_cast<uint32_t>(kDefaultAlignment);
    }
    info.is_external_input = true;
    tensors_.push_back(std::move(info));
    producer_node_.push_back(kInvalidId);
    input_ids_.push_back(tensors_.back().id);
    out_tensor_id = tensors_.back().id;
    return Status::ok();
}

Status GraphBuilder::add_node(std::string_view domain, std::string_view op_name,
                              const std::vector<uint32_t>& input_ids,
                              uint32_t output_count,
                              const AttrMap& attrs,
                              const std::vector<TensorDesc>& explicit_out_descs,
                              std::vector<uint32_t>& out_tensor_ids) {
    const std::string_view dom = domain.empty() ? std::string_view(default_domain_) : domain;
    const OpSchema* schema = opset_.resolve(dom, op_name, opset_version_);
    if (!schema) {
        return Status::error(StatusCode::NotFound,
                             "op '" + std::string(dom) + "." + std::string(op_name) +
                             "' not found for opset v" + std::to_string(opset_version_));
    }

    std::vector<TensorDesc> in_descs;
    in_descs.reserve(input_ids.size());
    for (uint32_t tid : input_ids) {
        if (tid == kInvalidId) continue;
        if (tid >= tensors_.size()) {
            return Status::error(StatusCode::GraphError, "add_node references unknown input tensor id");
        }
        in_descs.push_back(tensors_[tid].desc);
    }

    AttrMap resolved_attrs;
    if (Status st = schema->resolve_attrs(attrs, resolved_attrs); !st) return st;

    std::vector<TensorDesc> out_descs;
    if (!explicit_out_descs.empty()) {
        out_descs = explicit_out_descs;
    } else if (schema->infer_outputs) {
        OpCallView infer_call{in_descs, resolved_attrs, {}};
        if (Status st = schema->validate_call(infer_call); !st) return st;
        if (Status st = schema->infer_outputs(infer_call, out_descs); !st) return st;
    } else {
        return Status::error(StatusCode::VerifyFailed,
                             schema->qualified_name() + ": explicit output descriptors required");
    }

    if (output_count != 0 && output_count != static_cast<uint32_t>(out_descs.size())) {
        return Status::error(StatusCode::VerifyFailed,
                             schema->qualified_name() + ": output_count mismatch");
    }

    if (Status st = schema->validate_call(OpCallView{in_descs, resolved_attrs, out_descs}); !st) {
        return st;
    }

    const uint32_t node_index = static_cast<uint32_t>(nodes_.size());
    GraphNode node;
    node.node_index = node_index;
    node.op_id = schema->id;
    node.domain = schema->domain;
    node.op_name = schema->name;
    node.since_version = schema->since_version;
    node.qualified_name = schema->qualified_name();
    node.inputs = input_ids;
    node.attrs = std::move(resolved_attrs);
    node.flags = schema->flags;

    out_tensor_ids.clear();
    out_tensor_ids.reserve(out_descs.size());
    node.outputs.reserve(out_descs.size());
    for (size_t i = 0; i < out_descs.size(); ++i) {
        TensorInfo info;
        info.id = static_cast<uint32_t>(tensors_.size());
        info.name = node.op_name + "_" + std::to_string(node_index) + "_out" + std::to_string(i);
        info.desc = out_descs[i];
        if (info.desc.layout == LayoutKind::DenseContiguous) {
            info.desc.fill_contiguous_strides();
        }
        if (info.desc.align_bytes == 0) {
            info.desc.align_bytes = static_cast<uint32_t>(kDefaultAlignment);
        }
        tensors_.push_back(std::move(info));
        producer_node_.push_back(node_index);
        node.outputs.push_back(tensors_.back().id);
        out_tensor_ids.push_back(tensors_.back().id);
    }

    nodes_.push_back(std::move(node));
    return Status::ok();
}

Status GraphBuilder::mark_output(uint32_t tensor_id, std::string name) {
    if (tensor_id >= tensors_.size()) {
        return Status::error(StatusCode::GraphError, "mark_output references unknown tensor id");
    }
    if (!tensors_[tensor_id].is_external_output) {
        tensors_[tensor_id].is_external_output = true;
        output_ids_.push_back(tensor_id);
    }
    if (!name.empty()) {
        tensors_[tensor_id].name = std::move(name);
    }
    return Status::ok();
}

Status GraphBuilder::finalize(Graph& out_graph) const {
    if (output_ids_.empty()) {
        return Status::error(StatusCode::GraphError, "graph must declare at least one output");
    }
    Graph g;
    g.domain = default_domain_;
    g.opset_version = opset_version_;
    g.tensors = tensors_;
    g.nodes = nodes_;
    g.input_ids = input_ids_;
    g.output_ids = output_ids_;
    if (Status st = g.validate(opset_); !st) return st;
    out_graph = std::move(g);
    return Status::ok();
}

} // namespace loom
