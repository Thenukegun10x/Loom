#include "loom/graph.hpp"
#include "exec/hip_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace loom {

namespace {

// Backward reachability DCE from outputs and non-pure nodes, followed by
// deterministic Kahn topological sort (min node_index first).
// Side-effect nodes with `SlotSpec::mutates` slots also impose exact RAW/WAW
// ordering edges to later-indexed nodes accessing the same tensor id.
Status compute_live_topo_order(const Graph& graph, const OpsetRegistry& opset, std::vector<uint32_t>& out_order) {
    const size_t n_nodes = graph.nodes.size();
    const size_t n_tensors = graph.tensors.size();
    std::vector<uint32_t> producer(n_tensors, kInvalidId);
    for (uint32_t ni = 0; ni < static_cast<uint32_t>(n_nodes); ++ni) {
        for (uint32_t tid : graph.nodes[ni].outputs) {
            producer[tid] = ni;
        }
    }

    std::vector<uint8_t> live(n_nodes, 0);
    std::queue<uint32_t> work;
    for (uint32_t tid : graph.output_ids) {
        if (tid < n_tensors && producer[tid] != kInvalidId && !live[producer[tid]]) {
            live[producer[tid]] = 1;
            work.push(producer[tid]);
        }
    }
    for (uint32_t ni = 0; ni < static_cast<uint32_t>(n_nodes); ++ni) {
        if (!has_flag(graph.nodes[ni].flags, OpFlags::Pure) && !live[ni]) {
            live[ni] = 1;
            work.push(ni);
        }
    }

    while (!work.empty()) {
        const uint32_t u = work.front();
        work.pop();
        for (uint32_t tid : graph.nodes[u].inputs) {
            if (tid == kInvalidId || tid >= n_tensors) continue;
            const uint32_t p = producer[tid];
            if (p != kInvalidId && !live[p]) {
                live[p] = 1;
                work.push(p);
            }
        }
    }

    std::vector<uint32_t> indeg(n_nodes, 0);
    std::vector<std::vector<uint32_t>> adj(n_nodes);
    std::vector<std::unordered_set<uint32_t>> seen_preds(n_nodes);
    auto add_edge = [&](uint32_t u, uint32_t v) {
        if (u != v && seen_preds[v].insert(u).second) {
            adj[u].push_back(v);
            ++indeg[v];
        }
    };
    size_t live_count = 0;
    std::vector<uint32_t> last_mutator(n_tensors, kInvalidId);
    for (uint32_t ni = 0; ni < static_cast<uint32_t>(n_nodes); ++ni) {
        if (!live[ni]) continue;
        ++live_count;
        for (uint32_t tid : graph.nodes[ni].inputs) {
            if (tid == kInvalidId || tid >= n_tensors) continue;
            const uint32_t p = producer[tid];
            if (p != kInvalidId && live[p]) add_edge(p, ni);
            // Any read/write after a prior mutator on the same tensor must follow it.
            if (last_mutator[tid] != kInvalidId) add_edge(last_mutator[tid], ni);
        }
        const OpSchema* schema = opset.find_by_id(graph.nodes[ni].op_id);
        if (schema) {
            size_t slot = 0;
            for (uint32_t tid : graph.nodes[ni].inputs) {
                if (tid == kInvalidId || tid >= n_tensors) continue;
                if (slot < schema->inputs.size() && schema->inputs[slot].mutates) {
                    last_mutator[tid] = ni;
                }
                ++slot;
            }
        }
    }

    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (uint32_t ni = 0; ni < static_cast<uint32_t>(n_nodes); ++ni) {
        if (live[ni] && indeg[ni] == 0) ready.push(ni);
    }

    out_order.clear();
    out_order.reserve(live_count);
    while (!ready.empty()) {
        const uint32_t u = ready.top();
        ready.pop();
        out_order.push_back(u);
        for (uint32_t v : adj[u]) {
            if (--indeg[v] == 0) ready.push(v);
        }
    }

    if (out_order.size() != live_count) {
        return Status::error(StatusCode::GraphError, "cycle detected while scheduling live nodes");
    }
    return Status::ok();
}

} // namespace

// ---------------- Bindings ----------------

Bindings::Bindings(const Executable& exec)
    : inputs_(exec.input_count(), nullptr), outputs_(exec.output_count(), nullptr) {}

Status Bindings::set_input(uint32_t index, void* ptr) {
    if (index >= inputs_.size()) {
        return Status::error(StatusCode::InvalidArg, "input binding index out of range");
    }
    inputs_[index] = ptr;
    return Status::ok();
}

Status Bindings::set_output(uint32_t index, void* ptr) {
    if (index >= outputs_.size()) {
        return Status::error(StatusCode::InvalidArg, "output binding index out of range");
    }
    outputs_[index] = ptr;
    return Status::ok();
}

bool Bindings::is_complete() const {
    for (void* p : inputs_) {
        if (!p) return false;
    }
    for (void* p : outputs_) {
        if (!p) return false;
    }
    return true;
}

// ---------------- Executable ----------------

Executable::~Executable() {
    release_hip_graph();
    release_storage();
}

Executable::Executable(Executable&& other) noexcept {
    *this = std::move(other);
}

Executable& Executable::operator=(Executable&& other) noexcept {
    if (this != &other) {
        release_hip_graph();
        release_storage();
        device_ = other.device_;
        target_arch_ = std::move(other.target_arch_);
        enable_hip_graph_ = other.enable_hip_graph_;
        hip_graph_eligible_ = other.hip_graph_eligible_;
        event_timeout_ms_ = other.event_timeout_ms_;
        input_count_ = other.input_count_;
        output_count_ = other.output_count_;
        plan_ = std::move(other.plan_);
        nodes_ = std::move(other.nodes_);
        flat_buffers_ = std::move(other.flat_buffers_);
        arena_ptr_ = other.arena_ptr_;
        workspace_ptr_ = other.workspace_ptr_;
        hip_graph_ = other.hip_graph_;
        hip_graph_exec_ = other.hip_graph_exec_;
        hip_done_event_ = other.hip_done_event_;
        captured_ptrs_ = std::move(other.captured_ptrs_);
        launch_count_ = other.launch_count_;
        hip_graph_replay_count_ = other.hip_graph_replay_count_;

        other.arena_ptr_ = nullptr;
        other.workspace_ptr_ = nullptr;
        other.hip_graph_ = nullptr;
        other.hip_graph_exec_ = nullptr;
        other.hip_done_event_ = nullptr;
        other.input_count_ = 0;
        other.output_count_ = 0;
        other.launch_count_ = 0;
        other.hip_graph_replay_count_ = 0;
    }
    return *this;
}

void Executable::release_storage() {
    if (device_ == DeviceType::Hip) {
        detail::free_hip(arena_ptr_);
        detail::free_hip(workspace_ptr_);
    } else {
        detail::free_cpu_aligned(arena_ptr_);
        detail::free_cpu_aligned(workspace_ptr_);
    }
    arena_ptr_ = nullptr;
    workspace_ptr_ = nullptr;
}

void Executable::release_hip_graph() {
    detail::destroy_hip_graph(hip_graph_, hip_graph_exec_, hip_done_event_);
    captured_ptrs_.clear();
}

Status Executable::allocate_storage() {
    release_storage();
    if (device_ == DeviceType::Hip) {
        if (Status st = detail::alloc_hip(plan_.total_arena_bytes, &arena_ptr_); !st) return st;
        if (Status st = detail::alloc_hip(plan_.max_workspace_bytes, &workspace_ptr_); !st) {
            release_storage();
            return st;
        }
    } else {
        if (plan_.total_arena_bytes > 0) {
            arena_ptr_ = detail::alloc_cpu_aligned(plan_.total_arena_bytes, kDefaultAlignment);
            if (!arena_ptr_) {
                return Status::error(StatusCode::OutOfMemory, "CPU arena allocation failed");
            }
        }
        if (plan_.max_workspace_bytes > 0) {
            workspace_ptr_ = detail::alloc_cpu_aligned(plan_.max_workspace_bytes, kDefaultAlignment);
            if (!workspace_ptr_) {
                release_storage();
                return Status::error(StatusCode::OutOfMemory, "CPU workspace allocation failed");
            }
        }
    }
    return Status::ok();
}

Status Executable::compile(const Graph& graph,
                           const OpsetRegistry& opset,
                           const KernelRegistry& kernels,
                           const CompileOptions& opts,
                           Executable& out_exec) {
    if (Status st = graph.validate(opset); !st) return st;

    std::vector<uint32_t> topo_order;
    if (Status st = compute_live_topo_order(graph, opset, topo_order); !st) return st;

    std::vector<const KernelEntry*> selected(graph.nodes.size(), nullptr);
    std::vector<size_t> node_ws(graph.nodes.size(), 0);
    bool all_hip_graph_safe = (opts.device == DeviceType::Hip && opts.enable_hip_graph);

    for (uint32_t ni : topo_order) {
        const GraphNode& node = graph.nodes[ni];
        std::vector<TensorDesc> in_descs;
        in_descs.reserve(node.inputs.size());
        for (uint32_t tid : node.inputs) {
            if (tid != kInvalidId) in_descs.push_back(graph.tensors[tid].desc);
        }
        std::vector<TensorDesc> out_descs;
        out_descs.reserve(node.outputs.size());
        for (uint32_t tid : node.outputs) {
            out_descs.push_back(graph.tensors[tid].desc);
        }

        KernelMatchQuery q;
        q.op_id = node.op_id;
        q.arch = (opts.device == DeviceType::Cpu) ? "cpu" : std::string_view(opts.target_arch);
        q.device = opts.device;
        q.preferred_backend = opts.preferred_backend;
        q.inputs = &in_descs;
        q.outputs = &out_descs;
        q.attrs = &node.attrs;

        const KernelEntry* k = kernels.select(q, node.qualified_name);
        if (!k) {
            return Status::error(StatusCode::NotFound,
                                 "no matching kernel for " + node.qualified_name +
                                 " [" + DispatchTable::make_dtypes_key(in_descs, out_descs) + "]");
        }
        selected[ni] = k;
        node_ws[ni] = k->workspace_fn ? k->workspace_fn(q) : k->workspace_bytes;
        if (!k->hip_graph_safe || !has_flag(node.flags, OpFlags::HipGraphSafe)) {
            all_hip_graph_safe = false;
        }
    }

    ArenaPlan plan;
    if (Status st = build_arena_plan(graph, opset, topo_order, node_ws, opts.arena_alignment, plan); !st) {
        return st;
    }

    std::unordered_map<uint32_t, uint32_t> ext_in_idx;
    for (uint32_t i = 0; i < static_cast<uint32_t>(graph.input_ids.size()); ++i) {
        ext_in_idx[graph.input_ids[i]] = i;
    }
    std::unordered_map<uint32_t, uint32_t> ext_out_idx;
    for (uint32_t i = 0; i < static_cast<uint32_t>(graph.output_ids.size()); ++i) {
        ext_out_idx[graph.output_ids[i]] = i;
    }

    Executable exec;
    exec.device_ = opts.device;
    exec.target_arch_ = (opts.device == DeviceType::Cpu) ? "cpu" : opts.target_arch;
    exec.enable_hip_graph_ = opts.enable_hip_graph;
    exec.hip_graph_eligible_ = all_hip_graph_safe && !topo_order.empty();
    exec.event_timeout_ms_ = opts.event_timeout_ms > 0 ? opts.event_timeout_ms : 30000;
    exec.input_count_ = graph.input_ids.size();
    exec.output_count_ = graph.output_ids.size();
    exec.plan_ = std::move(plan);

    size_t max_bufs = 0;
    exec.nodes_.reserve(topo_order.size());
    for (uint32_t ni : topo_order) {
        const GraphNode& node = graph.nodes[ni];
        CompiledNode cn;
        cn.orig_node_index = node.node_index;
        cn.qualified_name = node.qualified_name;
        cn.kernel = selected[ni];
        cn.host_only = has_flag(node.flags, OpFlags::ViewAlias);
        cn.attrs = node.attrs;
        cn.workspace_bytes = node_ws[ni];

        cn.input_descs.reserve(node.inputs.size());
        cn.input_ids.reserve(node.inputs.size());
        cn.buffer_slots.reserve(node.inputs.size() + node.outputs.size());
        for (uint32_t tid : node.inputs) {
            if (tid == kInvalidId) continue;
            cn.input_ids.push_back(tid);
            cn.input_descs.push_back(graph.tensors[tid].desc);
            BufferSlot slot;
            if (auto it = ext_in_idx.find(tid); it != ext_in_idx.end()) {
                slot.kind = SlotKind::ExternalInput;
                slot.index = it->second;
            } else if (auto it = ext_out_idx.find(tid); it != ext_out_idx.end()) {
                slot.kind = SlotKind::ExternalOutput;
                slot.index = it->second;
            } else {
                slot.kind = SlotKind::Arena;
                slot.offset = exec.plan_.tensor_offsets[tid];
            }
            cn.buffer_slots.push_back(slot);
        }

        cn.output_descs.reserve(node.outputs.size());
        cn.output_ids.reserve(node.outputs.size());
        for (uint32_t tid : node.outputs) {
            cn.output_ids.push_back(tid);
            cn.output_descs.push_back(graph.tensors[tid].desc);
            BufferSlot slot;
            if (auto it = ext_out_idx.find(tid); it != ext_out_idx.end()) {
                slot.kind = SlotKind::ExternalOutput;
                slot.index = it->second;
            } else if (auto it = ext_in_idx.find(tid); it != ext_in_idx.end()) {
                slot.kind = SlotKind::ExternalInput;
                slot.index = it->second;
            } else {
                slot.kind = SlotKind::Arena;
                slot.offset = exec.plan_.tensor_offsets[tid];
            }
            cn.buffer_slots.push_back(slot);
        }

        max_bufs = std::max(max_bufs, cn.buffer_slots.size());
        exec.nodes_.push_back(std::move(cn));
    }

    exec.flat_buffers_.assign(max_bufs, nullptr);
    if (Status st = exec.allocate_storage(); !st) return st;

    out_exec = std::move(exec);
    return Status::ok();
}

bool Executable::pointers_match_capture(const Bindings& bindings) const {
    if (!hip_graph_exec_) return false;
    const auto& ins = bindings.inputs();
    const auto& outs = bindings.outputs();
    if (captured_ptrs_.size() != ins.size() + outs.size()) return false;
    for (size_t i = 0; i < ins.size(); ++i) {
        if (captured_ptrs_[i] != ins[i]) return false;
    }
    for (size_t i = 0; i < outs.size(); ++i) {
        if (captured_ptrs_[ins.size() + i] != outs[i]) return false;
    }
    return true;
}

Status Executable::run_linear(const Bindings& bindings, void* stream) {
    const auto& ins = bindings.inputs();
    const auto& outs = bindings.outputs();
    auto* arena_bytes = static_cast<uint8_t*>(arena_ptr_);

    for (const CompiledNode& cn : nodes_) {
        for (size_t i = 0; i < cn.buffer_slots.size(); ++i) {
            const BufferSlot& slot = cn.buffer_slots[i];
            if (slot.kind == SlotKind::ExternalInput) {
                flat_buffers_[i] = ins[slot.index];
            } else if (slot.kind == SlotKind::ExternalOutput) {
                flat_buffers_[i] = outs[slot.index];
            } else {
                flat_buffers_[i] = arena_bytes + slot.offset;
            }
        }

        LaunchContext ctx;
        ctx.stream = stream;
        ctx.workspace = workspace_ptr_;
        ctx.workspace_bytes = cn.workspace_bytes;
        ctx.inputs = cn.input_descs.data();
        ctx.num_inputs = static_cast<uint32_t>(cn.input_descs.size());
        ctx.outputs = cn.output_descs.data();
        ctx.num_outputs = static_cast<uint32_t>(cn.output_descs.size());
        ctx.attrs = &cn.attrs;

        if (Status st = cn.kernel->launch(flat_buffers_.data(), ctx); !st) return st;
    }
    return Status::ok();
}

Status Executable::profile_nodes(const Bindings& bindings, void* stream, int iters,
                                 std::vector<NodeProfile>& out_summary,
                                 double* out_wall_ms) {
    out_summary.clear();
    if (out_wall_ms) *out_wall_ms = 0.0;
    if (!bindings.is_complete()) {
        return Status::error(StatusCode::InvalidArg, "bindings are incomplete");
    }
    if (iters <= 0) iters = 1;
#if LOOM_HAS_HIP
    hipStream_t hs = static_cast<hipStream_t>(stream);
    // Warm up once before timing.
    if (Status st = run_linear(bindings, stream); !st) return st;
    if (hipStreamSynchronize(hs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "profile warmup sync failed");
    }
    // Event-free graph wall time: this is the trustworthy total. Per-node HIP
    // events add stream/record overhead that can dominate tiny M=1 kernels.
    {
        const auto w0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            if (Status st = run_linear(bindings, stream); !st) return st;
        }
        if (hipStreamSynchronize(hs) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "profile wall sync failed");
        }
        const auto w1 = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count() / iters;
        if (out_wall_ms) *out_wall_ms = wall_ms;
    }
    std::vector<int> ev_start(nodes_.size(), -1), ev_end(nodes_.size(), -1);
    size_t timed_nodes = 0;
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].host_only) continue;
        ev_start[i] = static_cast<int>(timed_nodes);
        ++timed_nodes;
        ev_end[i] = static_cast<int>(timed_nodes);
    }
    std::vector<hipEvent_t> evs(timed_nodes + 1, nullptr);
    for (auto& ev : evs) {
        if (hipEventCreate(&ev) != hipSuccess) {
            for (auto x : evs) if (x) (void)hipEventDestroy(x);
            return Status::error(StatusCode::BackendError, "hipEventCreate failed");
        }
    }
    auto enqueue_all = [&]() -> Status {
        (void)hipEventRecordWithFlags(evs[0], hs, hipEventRecordExternal);
        for (size_t i = 0; i < nodes_.size(); ++i) {
            const CompiledNode& cn = nodes_[i];
            const size_t nbuf = cn.buffer_slots.size();
            for (size_t b = 0; b < nbuf; ++b) {
                const BufferSlot& slot = cn.buffer_slots[b];
                if (slot.kind == SlotKind::ExternalInput) flat_buffers_[b] = bindings.inputs()[slot.index];
                else if (slot.kind == SlotKind::ExternalOutput) flat_buffers_[b] = bindings.outputs()[slot.index];
                else flat_buffers_[b] = static_cast<uint8_t*>(arena_ptr_) + slot.offset;
            }
            LaunchContext ctx;
            ctx.stream = stream;
            ctx.workspace = workspace_ptr_;
            ctx.workspace_bytes = cn.workspace_bytes;
            ctx.inputs = cn.input_descs.data();
            ctx.num_inputs = static_cast<uint32_t>(cn.input_descs.size());
            ctx.outputs = cn.output_descs.data();
            ctx.num_outputs = static_cast<uint32_t>(cn.output_descs.size());
            ctx.attrs = &cn.attrs;
            if (Status st = cn.kernel->launch(flat_buffers_.data(), ctx); !st) return st;
            if (ev_end[i] >= 0) {
                (void)hipEventRecordWithFlags(evs[ev_end[i]], hs, hipEventRecordExternal);
            }
        }
        return Status::ok();
    };
    hipGraph_t pg = nullptr;
    hipGraphExec_t pge = nullptr;
    bool use_graph = false;
    if (hip_graph_eligible_ && hipStreamBeginCapture(hs, hipStreamCaptureModeGlobal) == hipSuccess) {
        Status cst = enqueue_all();
        if (hipStreamEndCapture(hs, &pg) == hipSuccess && cst && pg &&
            hipGraphInstantiate(&pge, pg, nullptr, nullptr, 0) == hipSuccess && pge) {
            use_graph = true;
            // Warm up graph once.
            if (hipGraphLaunch(pge, hs) != hipSuccess || hipStreamSynchronize(hs) != hipSuccess) {
                use_graph = false;
            }
        }
    }
    std::vector<double> node_ms(nodes_.size(), 0.0);
    for (int it = 0; it < iters; ++it) {
        if (use_graph) {
            if (hipGraphLaunch(pge, hs) != hipSuccess) {
                (void)hipGraphExecDestroy(pge);
                (void)hipGraphDestroy(pg);
                for (auto x : evs) (void)hipEventDestroy(x);
                return Status::error(StatusCode::BackendError, "profile hipGraphLaunch failed");
            }
        } else {
            if (Status st = enqueue_all(); !st) {
                if (pge) (void)hipGraphExecDestroy(pge);
                if (pg) (void)hipGraphDestroy(pg);
                for (auto x : evs) (void)hipEventDestroy(x);
                return st;
            }
        }
        if (hipStreamSynchronize(hs) != hipSuccess) {
            if (pge) (void)hipGraphExecDestroy(pge);
            if (pg) (void)hipGraphDestroy(pg);
            for (auto x : evs) (void)hipEventDestroy(x);
            return Status::error(StatusCode::BackendError, "profile sync failed");
        }
        for (size_t i = 0; i < nodes_.size(); ++i) {
            if (ev_end[i] < 0) continue;
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, evs[ev_start[i]], evs[ev_end[i]]);
            node_ms[i] += static_cast<double>(ms);
        }
    }
    if (pge) (void)hipGraphExecDestroy(pge);
    if (pg) (void)hipGraphDestroy(pg);
    for (auto x : evs) (void)hipEventDestroy(x);
    std::unordered_map<std::string, size_t> bucket;
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const CompiledNode& cn = nodes_[i];
        std::string lbl = cn.qualified_name + " (" + (cn.kernel ? cn.kernel->variant_id : "?") + ")";
        if (cn.qualified_name.find("linear") != std::string::npos && !cn.input_descs.empty() && !cn.output_descs.empty()) {
            const auto& xd = cn.input_descs[0];
            const auto& yd = cn.output_descs[0];
            lbl += " [" + std::to_string(xd.dims[0]) + "x" + std::to_string(xd.dims[xd.rank - 1]) + "->" + std::to_string(yd.dims[yd.rank - 1]) + "]";
        }
        const double ms = cn.host_only ? 0.0 : node_ms[i] / iters;
        auto it = bucket.find(lbl);
        if (it == bucket.end()) {
            bucket[lbl] = out_summary.size();
            NodeProfile np;
            np.label = std::move(lbl);
            np.count = 1u;
            np.total_ms = ms;
            np.host_only = cn.host_only;
            out_summary.push_back(std::move(np));
        } else {
            NodeProfile& np = out_summary[it->second];
            np.count += 1u;
            np.total_ms += ms;
            if (!cn.host_only) np.host_only = false;
        }
    }
    std::sort(out_summary.begin(), out_summary.end(),
              [](const NodeProfile& a, const NodeProfile& b) { return a.total_ms > b.total_ms; });

    // Optional event-free ablation: true in-graph cost per bucket = T(full) - T(without bucket).
    // Nodes producing INT32 outputs (routing ids / sort) are never skipped to keep indices valid.
    if (const char* ab = std::getenv("LOOM_PROFILE_ABLATE"); profile_ablate_ && ab && ab[0] == '1') {
        std::vector<std::string> node_lbl(nodes_.size());
        for (size_t i = 0; i < nodes_.size(); ++i) {
            const CompiledNode& cn = nodes_[i];
            std::string lbl = cn.qualified_name + " (" + (cn.kernel ? cn.kernel->variant_id : "?") + ")";
            if (cn.qualified_name.find("linear") != std::string::npos && !cn.input_descs.empty() && !cn.output_descs.empty()) {
                const auto& xd = cn.input_descs[0];
                const auto& yd = cn.output_descs[0];
                lbl += " [" + std::to_string(xd.dims[0]) + "x" + std::to_string(xd.dims[xd.rank - 1]) + "->" + std::to_string(yd.dims[yd.rank - 1]) + "]";
            }
            node_lbl[i] = std::move(lbl);
        }
        double ms_out_wall = 0.0;
        auto time_graph = [&](const std::vector<uint8_t>& skip, double& ms_out) -> Status {
            auto enq = [&]() -> Status {
                for (size_t i = 0; i < nodes_.size(); ++i) {
                    if (skip[i]) continue;
                    const CompiledNode& cn = nodes_[i];
                    for (size_t b = 0; b < cn.buffer_slots.size(); ++b) {
                        const BufferSlot& slot = cn.buffer_slots[b];
                        if (slot.kind == SlotKind::ExternalInput) flat_buffers_[b] = bindings.inputs()[slot.index];
                        else if (slot.kind == SlotKind::ExternalOutput) flat_buffers_[b] = bindings.outputs()[slot.index];
                        else flat_buffers_[b] = static_cast<uint8_t*>(arena_ptr_) + slot.offset;
                    }
                    LaunchContext ctx;
                    ctx.stream = stream;
                    ctx.workspace = workspace_ptr_;
                    ctx.workspace_bytes = cn.workspace_bytes;
                    ctx.inputs = cn.input_descs.data();
                    ctx.num_inputs = static_cast<uint32_t>(cn.input_descs.size());
                    ctx.outputs = cn.output_descs.data();
                    ctx.num_outputs = static_cast<uint32_t>(cn.output_descs.size());
                    ctx.attrs = &cn.attrs;
                    if (Status st = cn.kernel->launch(flat_buffers_.data(), ctx); !st) return st;
                }
                return Status::ok();
            };
            hipGraph_t g = nullptr;
            hipGraphExec_t ge = nullptr;
            if (hipStreamBeginCapture(hs, hipStreamCaptureModeGlobal) != hipSuccess)
                return Status::error(StatusCode::BackendError, "ablate capture begin failed");
            Status cst = enq();
            if (hipStreamEndCapture(hs, &g) != hipSuccess || !cst || !g ||
                hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) != hipSuccess || !ge) {
                if (g) (void)hipGraphDestroy(g);
                return cst ? Status::error(StatusCode::BackendError, "ablate capture failed") : cst;
            }
            hipEvent_t e0 = nullptr, e1 = nullptr;
            (void)hipEventCreate(&e0);
            (void)hipEventCreate(&e1);
            size_t n_graph_nodes = 0;
            (void)hipGraphGetNodes(g, nullptr, &n_graph_nodes);
            hipError_t le = hipSuccess;
            for (int w = 0; w < 5; ++w) { hipError_t e = hipGraphLaunch(ge, hs); if (e != hipSuccess) le = e; }
            (void)hipStreamSynchronize(hs);
            const int reps = 50;
            const auto c0 = std::chrono::steady_clock::now();
            (void)hipEventRecord(e0, hs);
            for (int r = 0; r < reps; ++r) { hipError_t e = hipGraphLaunch(ge, hs); if (e != hipSuccess) le = e; }
            (void)hipEventRecord(e1, hs);
            (void)hipEventSynchronize(e1);
            (void)hipStreamSynchronize(hs);
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count() / reps;
            if (le != hipSuccess || std::getenv("LOOM_PROFILE_ABLATE_VERBOSE"))
                std::fprintf(stderr, "[ablate]    graph nodes=%zu launch_err=%s wall=%.3f ms\n", n_graph_nodes, hipGetErrorString(le), wall);
            ms_out_wall = wall;
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            (void)ms;
            ms_out = wall;  // hipEvent timing around hipGraphLaunch is unreliable on Windows; use wall clock.
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
            (void)hipGraphExecDestroy(ge);
            (void)hipGraphDestroy(g);
            return Status::ok();
        };
        std::vector<uint8_t> none(nodes_.size(), 0);
        double full_ms = 0.0;
        if (Status st = time_graph(none, full_ms); !st) return st;
        std::fprintf(stderr, "\n[ablate] full graph (no events) = %.3f ms, nodes=%zu\n", full_ms, nodes_.size());
        // Routing nodes produce expert indices consumed by MoE kernels; never skip them.
        auto is_pinned = [&](size_t i) {
            return node_lbl[i].find("topk_route") != std::string::npos || node_lbl[i].find("align_sort") != std::string::npos;
        };
        // Isolation baseline: graph with only the pinned routing nodes.
        std::vector<uint8_t> only_pinned(nodes_.size(), 1);
        for (size_t i = 0; i < nodes_.size(); ++i) if (is_pinned(i)) only_pinned[i] = 0;
        double pinned_ms = 0.0;
        if (Status st = time_graph(only_pinned, pinned_ms); !st) return st;
        std::fprintf(stderr, "[ablate] routing-only graph = %.3f ms (delta = remove bucket from full graph; iso = bucket alone + routing - routing-only)\n", pinned_ms);
        // Optional groups: LOOM_PROFILE_ABLATE_GROUPS="name:sub1|sub2;name2:sub3"
        std::vector<std::pair<std::string, std::vector<std::string>>> groups;
        if (const char* gs = std::getenv("LOOM_PROFILE_ABLATE_GROUPS"); gs && gs[0]) {
            std::string all(gs);
            size_t a0 = 0;
            while (a0 < all.size()) {
                size_t a1 = all.find(';', a0);
                if (a1 == std::string::npos) a1 = all.size();
                std::string item = all.substr(a0, a1 - a0);
                const size_t c = item.find(':');
                if (c != std::string::npos) {
                    std::vector<std::string> subs;
                    std::string rest = item.substr(c + 1);
                    size_t b0 = 0;
                    while (b0 <= rest.size()) {
                        size_t b1 = rest.find('|', b0);
                        if (b1 == std::string::npos) b1 = rest.size();
                        if (b1 > b0) subs.push_back(rest.substr(b0, b1 - b0));
                        b0 = b1 + 1;
                    }
                    groups.emplace_back(item.substr(0, c), std::move(subs));
                }
                a0 = a1 + 1;
            }
        }
        for (const auto& grp : groups) {
            std::vector<uint8_t> skip(nodes_.size(), 0), keep(nodes_.size(), 1);
            size_t cnt = 0;
            for (size_t i = 0; i < nodes_.size(); ++i) {
                bool m = false;
                for (const auto& sub : grp.second) if (node_lbl[i].find(sub) != std::string::npos) m = true;
                if (is_pinned(i)) { keep[i] = 0; continue; }
                if (m) { skip[i] = 1; keep[i] = 0; ++cnt; }
            }
            double ms_wo = 0.0, ms_iso = 0.0;
            if (Status st = time_graph(skip, ms_wo); !st) return st;
            if (Status st = time_graph(keep, ms_iso); !st) return st;
            std::fprintf(stderr, "[ablate] group %-12s nodes=%3zu delta=%.3f ms iso=%.3f ms\n", grp.first.c_str(), cnt,
                         full_ms - ms_wo, ms_iso - pinned_ms);
        }
        double sum_delta = 0.0;
        double sum_iso = 0.0;
        std::vector<std::pair<double, std::string>> rows;
        for (const NodeProfile& np : out_summary) {
            std::vector<uint8_t> skip(nodes_.size(), 0);
            std::vector<uint8_t> keep(nodes_.size(), 1);
            bool pinned = false;
            size_t cnt = 0;
            for (size_t i = 0; i < nodes_.size(); ++i) {
                if (is_pinned(i)) keep[i] = 0;
                if (node_lbl[i] != np.label) continue;
                if (is_pinned(i)) pinned = true;
                skip[i] = 1;
                keep[i] = 0;
                ++cnt;
            }
            if (pinned) {
                char pb[96];
                std::snprintf(pb, sizeof(pb), " x%3zu iso(routing-only)=%.3f ms  ", cnt, pinned_ms);
                rows.emplace_back(-1e9, std::string(pb) + np.label + " (pinned)");
                continue;
            }
            if (np.host_only) {
                rows.emplace_back(-1e9, np.label + " (host view)");
                continue;
            }
            if (const char* ex = std::getenv("LOOM_PROFILE_ABLATE_EXCLUDE"); ex && ex[0]) {
                // Comma-separated substrings of labels that must not be skipped.
                std::string exs(ex);
                bool excluded = false;
                size_t s0 = 0;
                while (s0 <= exs.size()) {
                    size_t s1 = exs.find(',', s0);
                    if (s1 == std::string::npos) s1 = exs.size();
                    const std::string tok = exs.substr(s0, s1 - s0);
                    if (!tok.empty() && np.label.find(tok) != std::string::npos) excluded = true;
                    s0 = s1 + 1;
                }
                if (excluded) {
                    rows.emplace_back(-1e9, np.label + " (excluded)");
                    continue;
                }
            }
            std::fprintf(stderr, "[ablate] .. %s\n", np.label.c_str());
            std::fflush(stderr);
            double ms = 0.0, ms_iso = 0.0;
            if (Status st = time_graph(skip, ms); !st) return st;
            if (Status st = time_graph(keep, ms_iso); !st) return st;
            const double d = full_ms - ms;
            const double iso = ms_iso - pinned_ms;
            sum_delta += d;
            sum_iso += iso;
            char buf[128];
            std::snprintf(buf, sizeof(buf), " iso=%7.3f ms x%3zu (delta %.2f / iso %.2f us/node)  ", iso, cnt,
                          cnt ? 1000.0 * d / cnt : 0.0, cnt ? 1000.0 * iso / cnt : 0.0);
            rows.emplace_back(d, std::string(buf) + np.label);
        }
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& r : rows) {
            if (r.first < -1e8) std::fprintf(stderr, "   (skip)            %s\n", r.second.c_str());
            else std::fprintf(stderr, "  delta=%7.3f ms (%5.1f%%)%s\n", r.first, 100.0 * r.first / full_ms, r.second.c_str());
        }
        std::fprintf(stderr, "[ablate] sum of deltas = %.3f ms, sum of iso = %.3f ms (+ routing-only %.3f) vs full %.3f ms\n",
                     sum_delta, sum_iso, pinned_ms, full_ms);
    }
    return Status::ok();
#else
    (void)stream; (void)iters;
    return Status::error(StatusCode::Unsupported, "HIP disabled");
#endif
}

Status Executable::capture(const Bindings& bindings, void* stream) {
    if (!bindings.is_complete()) {
        return Status::error(StatusCode::InvalidArg, "bindings are incomplete");
    }
    if (!hip_graph_eligible_) {
        return Status::error(StatusCode::Unsupported, "executable is not eligible for HIP Graph capture");
    }
#if LOOM_HAS_HIP
    release_hip_graph();
    hipStream_t hs = static_cast<hipStream_t>(stream);
    hipError_t e = hipStreamBeginCapture(hs, hipStreamCaptureModeThreadLocal);
    if (e != hipSuccess) {
        return Status::error(StatusCode::BackendError,
                             std::string("hipStreamBeginCapture failed: ") + hipGetErrorString(e));
    }

    Status body_st = run_linear(bindings, stream);
    hipGraph_t graph = nullptr;
    e = hipStreamEndCapture(hs, &graph);
    if (!body_st) {
        if (graph) (void)hipGraphDestroy(graph);
        return body_st;
    }
    if (e != hipSuccess) {
        if (graph) (void)hipGraphDestroy(graph);
        return Status::error(StatusCode::BackendError,
                             std::string("hipStreamEndCapture failed: ") + hipGetErrorString(e));
    }

    size_t num_nodes = 0;
    e = hipGraphGetNodes(graph, nullptr, &num_nodes);
    if (e != hipSuccess || num_nodes == 0) {
        (void)hipGraphDestroy(graph);
        return Status::error(StatusCode::GraphError, "HIP Graph capture recorded zero nodes");
    }

    hipGraphExec_t exec = nullptr;
    e = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (e != hipSuccess) {
        (void)hipGraphDestroy(graph);
        return Status::error(StatusCode::BackendError,
                             std::string("hipGraphInstantiate failed: ") + hipGetErrorString(e));
    }

    hipEvent_t ev = nullptr;
    e = hipEventCreateWithFlags(&ev, hipEventDisableTiming);
    if (e != hipSuccess) {
        (void)hipGraphExecDestroy(exec);
        (void)hipGraphDestroy(graph);
        return Status::error(StatusCode::BackendError,
                             std::string("hipEventCreateWithFlags failed: ") + hipGetErrorString(e));
    }

    hip_graph_ = graph;
    hip_graph_exec_ = exec;
    hip_done_event_ = ev;
    captured_ptrs_.clear();
    captured_ptrs_.reserve(bindings.inputs().size() + bindings.outputs().size());
    captured_ptrs_.insert(captured_ptrs_.end(), bindings.inputs().begin(), bindings.inputs().end());
    captured_ptrs_.insert(captured_ptrs_.end(), bindings.outputs().begin(), bindings.outputs().end());
    return Status::ok();
#else
    (void)stream;
    return Status::error(StatusCode::Unsupported, "HIP runtime is disabled in this build");
#endif
}

Status Executable::run(const Bindings& bindings, void* stream) {
    if (!bindings.is_complete()) {
        return Status::error(StatusCode::InvalidArg, "bindings are incomplete");
    }
    ++launch_count_;

#if LOOM_HAS_HIP
    if (hip_graph_exec_ && pointers_match_capture(bindings)) {
        hipStream_t hs = static_cast<hipStream_t>(stream);
        hipError_t e = hipGraphLaunch(static_cast<hipGraphExec_t>(hip_graph_exec_), hs);
        if (e != hipSuccess) {
            return Status::error(StatusCode::BackendError,
                                 std::string("hipGraphLaunch failed: ") + hipGetErrorString(e));
        }
        e = hipEventRecord(static_cast<hipEvent_t>(hip_done_event_), hs);
        if (e != hipSuccess) {
            return Status::error(StatusCode::BackendError,
                                 std::string("hipEventRecord failed: ") + hipGetErrorString(e));
        }
        ++hip_graph_replay_count_;
        return detail::wait_event_bounded(static_cast<hipEvent_t>(hip_done_event_), event_timeout_ms_);
    }
#endif

    return run_linear(bindings, stream);
}

Status Executable::run_async(const Bindings& bindings, void* stream) {
    if (!bindings.is_complete()) {
        return Status::error(StatusCode::InvalidArg, "bindings are incomplete");
    }
    ++launch_count_;
#if LOOM_HAS_HIP
    if (hip_graph_exec_ && pointers_match_capture(bindings)) {
        hipStream_t hs = static_cast<hipStream_t>(stream);
        hipError_t e = hipGraphLaunch(static_cast<hipGraphExec_t>(hip_graph_exec_), hs);
        if (e != hipSuccess) {
            return Status::error(StatusCode::BackendError,
                                 std::string("hipGraphLaunch failed: ") + hipGetErrorString(e));
        }
        e = hipEventRecord(static_cast<hipEvent_t>(hip_done_event_), hs);
        if (e != hipSuccess) {
            return Status::error(StatusCode::BackendError,
                                 std::string("hipEventRecord failed: ") + hipGetErrorString(e));
        }
        ++hip_graph_replay_count_;
        return Status::ok();
    }
#endif
    return run_linear(bindings, stream);
}

// ---------------- EagerRunner ----------------

EagerRunner::EagerRunner(const OpsetRegistry& opset, const KernelRegistry& kernels, std::string target_arch)
    : opset_(opset), kernels_(kernels), target_arch_(std::move(target_arch)) {}

EagerRunner::~EagerRunner() {
    release_workspace();
}

void EagerRunner::release_workspace() {
    detail::free_cpu_aligned(cpu_workspace_);
    cpu_workspace_ = nullptr;
    cpu_workspace_bytes_ = 0;
    detail::free_hip(hip_workspace_);
    hip_workspace_ = nullptr;
    hip_workspace_bytes_ = 0;
}

Status EagerRunner::ensure_workspace(DeviceType device, size_t bytes) {
    if (bytes == 0) return Status::ok();
    if (device == DeviceType::Cpu) {
        if (bytes <= cpu_workspace_bytes_) return Status::ok();
        detail::free_cpu_aligned(cpu_workspace_);
        cpu_workspace_ = detail::alloc_cpu_aligned(bytes, kDefaultAlignment);
        if (!cpu_workspace_) {
            cpu_workspace_bytes_ = 0;
            return Status::error(StatusCode::OutOfMemory, "eager CPU workspace alloc failed");
        }
        cpu_workspace_bytes_ = bytes;
        return Status::ok();
    }
    if (bytes <= hip_workspace_bytes_) return Status::ok();
    detail::free_hip(hip_workspace_);
    hip_workspace_bytes_ = 0;
    if (Status st = detail::alloc_hip(bytes, &hip_workspace_); !st) return st;
    hip_workspace_bytes_ = bytes;
    return Status::ok();
}

Status EagerRunner::run_op(std::string_view domain,
                           std::string_view op_name,
                           uint32_t opset_version,
                           DeviceType device,
                           Backend preferred_backend,
                           const AttrMap& attrs,
                           const std::vector<TensorDesc>& input_descs,
                           void* const* input_ptrs,
                           const std::vector<TensorDesc>& output_descs,
                           void* const* output_ptrs,
                           void* stream) {
    const OpSchema* schema = opset_.resolve(domain, op_name, opset_version);
    if (!schema) {
        return Status::error(StatusCode::NotFound,
                             "op not found: " + std::string(domain) + "." + std::string(op_name));
    }

    AttrMap resolved_attrs;
    if (Status st = schema->resolve_attrs(attrs, resolved_attrs); !st) return st;
    if (Status st = schema->validate_call(OpCallView{input_descs, resolved_attrs, output_descs}); !st) {
        return st;
    }

    KernelMatchQuery q;
    q.op_id = schema->id;
    q.arch = (device == DeviceType::Cpu) ? "cpu" : std::string_view(target_arch_);
    q.device = device;
    q.preferred_backend = preferred_backend;
    q.inputs = &input_descs;
    q.outputs = &output_descs;
    q.attrs = &resolved_attrs;

    const KernelEntry* k = kernels_.select(q, schema->qualified_name());
    if (!k) {
        return Status::error(StatusCode::NotFound,
                             "no matching kernel for eager op " + schema->qualified_name());
    }

    const size_t ws_bytes = k->workspace_fn ? k->workspace_fn(q) : k->workspace_bytes;
    if (Status st = ensure_workspace(device, ws_bytes); !st) return st;

    std::vector<void*> flat;
    flat.reserve(input_descs.size() + output_descs.size());
    for (size_t i = 0; i < input_descs.size(); ++i) {
        if (!input_ptrs || !input_ptrs[i]) {
            return Status::error(StatusCode::InvalidArg, "eager input pointer is null");
        }
        flat.push_back(input_ptrs[i]);
    }
    for (size_t i = 0; i < output_descs.size(); ++i) {
        if (!output_ptrs || !output_ptrs[i]) {
            return Status::error(StatusCode::InvalidArg, "eager output pointer is null");
        }
        flat.push_back(output_ptrs[i]);
    }

    LaunchContext ctx;
    ctx.stream = stream;
    ctx.workspace = (device == DeviceType::Cpu) ? cpu_workspace_ : hip_workspace_;
    ctx.workspace_bytes = ws_bytes;
    ctx.inputs = input_descs.data();
    ctx.num_inputs = static_cast<uint32_t>(input_descs.size());
    ctx.outputs = output_descs.data();
    ctx.num_outputs = static_cast<uint32_t>(output_descs.size());
    ctx.attrs = &resolved_attrs;
    return k->launch(flat.data(), ctx);
}

} // namespace loom
