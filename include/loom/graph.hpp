#pragma once

#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace loom {

struct TensorInfo {
    uint32_t id = kInvalidId;
    std::string name;
    TensorDesc desc;
    bool is_external_input = false;
    bool is_external_output = false;
};

struct GraphNode {
    uint32_t node_index = 0;
    OpId op_id = kInvalidOpId;
    std::string domain;
    std::string op_name;
    uint32_t since_version = 0;
    std::string qualified_name;
    std::vector<uint32_t> inputs;
    std::vector<uint32_t> outputs;
    AttrMap attrs;
    OpFlags flags = OpFlags::None;
};

class Graph {
public:
    std::string domain = "core";
    uint32_t opset_version = 1u;
    std::vector<TensorInfo> tensors;
    std::vector<GraphNode> nodes;
    std::vector<uint32_t> input_ids;
    std::vector<uint32_t> output_ids;

    const TensorInfo* tensor(uint32_t id) const;
    Status validate(const OpsetRegistry& opset) const;
    // Human-readable SSA textual IR for debugging.
    std::string dump() const;
};

class GraphBuilder {
public:
    GraphBuilder(const OpsetRegistry& opset, std::string domain = "core", uint32_t opset_version = 1u);

    Status add_input(std::string name, const TensorDesc& desc, uint32_t& out_tensor_id);

    Status add_node(std::string_view domain, std::string_view op_name,
                    const std::vector<uint32_t>& input_ids,
                    uint32_t output_count,
                    const AttrMap& attrs,
                    const std::vector<TensorDesc>& explicit_out_descs,
                    std::vector<uint32_t>& out_tensor_ids);

    Status mark_output(uint32_t tensor_id, std::string name = {});
    Status finalize(Graph& out_graph) const;

private:
    const OpsetRegistry& opset_;
    std::string default_domain_;
    uint32_t opset_version_;
    std::vector<TensorInfo> tensors_;
    std::vector<GraphNode> nodes_;
    std::vector<uint32_t> input_ids_;
    std::vector<uint32_t> output_ids_;
    std::vector<uint32_t> producer_node_;
};

struct TensorInterval {
    uint32_t tensor_id = kInvalidId;
    uint32_t def_step = 0;
    uint32_t last_use_step = 0;
    size_t byte_size = 0;
    size_t alignment = kDefaultAlignment;
    size_t offset = 0;
    uint32_t alias_of = kInvalidId;
};

struct ArenaPlan {
    size_t total_arena_bytes = 0;
    size_t max_workspace_bytes = 0;
    // Indexed by tensor_id; kNoOffset means external or unused.
    static constexpr size_t kNoOffset = SIZE_MAX;
    std::vector<size_t> tensor_offsets;
    std::vector<TensorInterval> intervals;
};

Status build_arena_plan(const Graph& graph,
                        const OpsetRegistry& opset,
                        const std::vector<uint32_t>& topo_order,
                        const std::vector<size_t>& node_workspace_bytes,
                        size_t min_alignment,
                        ArenaPlan& out_plan);

Status verify_arena_plan(const ArenaPlan& plan);

struct CompileOptions {
    DeviceType device = DeviceType::Hip;
    Backend preferred_backend = Backend::Auto;
    std::string target_arch = "gfx1201";
    bool enable_hip_graph = true;
    bool defer_storage = false;
    bool defer_workspace = false;
    size_t arena_alignment = kDefaultAlignment;
    int event_timeout_ms = 30000;
};

enum class SlotKind : uint8_t {
    ExternalInput = 0,
    ExternalOutput = 1,
    Arena = 2,
};

struct BufferSlot {
    SlotKind kind = SlotKind::Arena;
    uint32_t index = 0; // External input/output index when external.
    size_t offset = 0;  // Arena byte offset when Arena.
};

struct CompiledNode {
    uint32_t orig_node_index = 0;
    std::string qualified_name;
    const KernelEntry* kernel = nullptr;
    bool host_only = false; // zero-GPU-work view op (e.g. reshape)
    std::vector<uint32_t> input_ids;
    std::vector<uint32_t> output_ids;
    std::vector<BufferSlot> buffer_slots;
    std::vector<TensorDesc> input_descs;
    std::vector<TensorDesc> output_descs;
    AttrMap attrs;
    size_t workspace_bytes = 0;
};

class Executable;

class Bindings {
public:
    explicit Bindings(const Executable& exec);

    Status set_input(uint32_t index, void* ptr);
    Status set_output(uint32_t index, void* ptr);

    const std::vector<void*>& inputs() const { return inputs_; }
    const std::vector<void*>& outputs() const { return outputs_; }
    bool is_complete() const;

private:
    std::vector<void*> inputs_;
    std::vector<void*> outputs_;
};

class Executable {
public:
    Executable() = default;
    ~Executable();

    Executable(const Executable&) = delete;
    Executable& operator=(const Executable&) = delete;
    Executable(Executable&& other) noexcept;
    Executable& operator=(Executable&& other) noexcept;

    static Status compile(const Graph& graph,
                          const OpsetRegistry& opset,
                          const KernelRegistry& kernels,
                          const CompileOptions& opts,
                          Executable& out_exec);

    // Explicitly captures a HIP Graph for the exact pointer tuple in `bindings`.
    Status capture(const Bindings& bindings, void* stream);
    // Binds caller-owned arena/workspace storage (caller ensures non-overlapping execution and lifetime).
    Status bind_external_storage(void* arena_ptr, size_t arena_bytes, void* workspace_ptr, size_t workspace_bytes);
    // Binds caller-owned workspace only (keeps arena self-owned; caller ensures non-overlapping execution and lifetime).
    Status bind_external_workspace(void* workspace_ptr, size_t workspace_bytes);
    bool has_bound_workspace() const { return workspace_ptr_ != nullptr; }

    // Hot path: zero hipMalloc, zero schema lookup, zero hash lookup.
    // Uses cached HIP Graph replay when eligible and pointers match.
    Status run(const Bindings& bindings, void* stream);
    // Enqueues the executable (HIP Graph replay or kernel stream) without waiting.
    // Caller must synchronize `stream` (or the executable's completion event) before
    // reading outputs or reusing host staging buffers written by async H2D copies.
    Status run_async(const Bindings& bindings, void* stream);

    size_t input_count() const { return input_count_; }
    size_t output_count() const { return output_count_; }
    size_t node_count() const { return nodes_.size(); }
    size_t arena_bytes() const { return plan_.total_arena_bytes; }
    size_t workspace_bytes() const { return plan_.max_workspace_bytes; }
    const ArenaPlan& arena_plan() const { return plan_; }
    DeviceType device() const { return device_; }
    bool hip_graph_eligible() const { return hip_graph_eligible_; }
    bool hip_graph_captured() const { return hip_graph_exec_ != nullptr; }
    uint64_t launch_count() const { return launch_count_; }
    uint64_t hip_graph_replay_count() const { return hip_graph_replay_count_; }
    // Human-readable lowered execution schedule & arena lifetime plan.
    std::string dump() const;

    // Opt-in per-node GPU timing (does not affect run() hot path).
    // Host-only ViewAlias nodes are reported with host_only=true and total_ms=0
    // (they receive no HIP events). When out_wall_ms is non-null it receives the
    // event-free per-iteration graph wall time.
    struct NodeProfile {
        std::string label;
        uint32_t count = 0;
        double total_ms = 0.0;
        bool host_only = false;
    };
    Status profile_nodes(const Bindings& bindings, void* stream, int iters,
                         std::vector<NodeProfile>& out_summary,
                         double* out_wall_ms = nullptr);
    // When LOOM_PROFILE_ABLATE=1, profile_nodes() also reports event-free in-graph
    // cost per op bucket (T(full) - T(without bucket)) for executables with this flag set.
    void set_profile_ablate(bool on) { profile_ablate_ = on; }

    // Optional post-node hook (used by ExpertTier offloading to remap expert slot IDs
    // or stage full layers). When non-empty, HIP Graph replay is bypassed.
    struct NodeHook {
        uint32_t node_index = 0;
        std::function<Status(void* const* bufs, const LaunchContext& ctx, void* stream)> before_launch;
        std::function<Status(void* const* bufs, const LaunchContext& ctx, void* stream)> after_launch;
    };
    void set_node_hooks(std::vector<NodeHook> hooks) {
        std::stable_sort(hooks.begin(), hooks.end(),
                         [](const NodeHook& a, const NodeHook& b) { return a.node_index < b.node_index; });
        node_hooks_ = std::move(hooks);
    }
    void set_after_run_cleanup(std::function<void()> fn) { after_run_cleanup_ = std::move(fn); }
    const std::vector<CompiledNode>& nodes() const { return nodes_; }

private:
    bool profile_ablate_ = false;
    std::vector<NodeHook> node_hooks_;
    std::function<void()> after_run_cleanup_;

private:
    Status allocate_storage(bool alloc_workspace = true);
    void release_storage();
    void release_hip_graph();
    Status run_linear(const Bindings& bindings, void* stream);
    bool pointers_match_capture(const Bindings& bindings) const;

    DeviceType device_ = DeviceType::Hip;
    std::string target_arch_ = "gfx1201";
    bool enable_hip_graph_ = true;
    bool hip_graph_eligible_ = false;
    int event_timeout_ms_ = 30000;
    size_t input_count_ = 0;
    size_t output_count_ = 0;
    ArenaPlan plan_;
    std::vector<CompiledNode> nodes_;
    // Pre-allocated scratch vector to avoid heap allocs during run_linear().
    std::vector<void*> flat_buffers_;
    void* arena_ptr_ = nullptr;
    void* workspace_ptr_ = nullptr;
    bool owns_arena_ = true;
    bool owns_workspace_ = true;
    void* hip_graph_ = nullptr;
    void* hip_graph_exec_ = nullptr;
    void* hip_done_event_ = nullptr;
    std::vector<void*> captured_ptrs_;
    uint64_t launch_count_ = 0;
    uint64_t hip_graph_replay_count_ = 0;
};

class EagerRunner {
public:
    EagerRunner(const OpsetRegistry& opset, const KernelRegistry& kernels, std::string target_arch = "gfx1201");
    ~EagerRunner();

    EagerRunner(const EagerRunner&) = delete;
    EagerRunner& operator=(const EagerRunner&) = delete;

    Status run_op(std::string_view domain,
                  std::string_view op_name,
                  uint32_t opset_version,
                  DeviceType device,
                  Backend preferred_backend,
                  const AttrMap& attrs,
                  const std::vector<TensorDesc>& input_descs,
                  void* const* input_ptrs,
                  const std::vector<TensorDesc>& output_descs,
                  void* const* output_ptrs,
                  void* stream);

private:
    Status ensure_workspace(DeviceType device, size_t bytes);
    void release_workspace();

    const OpsetRegistry& opset_;
    const KernelRegistry& kernels_;
    std::string target_arch_;
    void* cpu_workspace_ = nullptr;
    size_t cpu_workspace_bytes_ = 0;
    void* hip_workspace_ = nullptr;
    size_t hip_workspace_bytes_ = 0;
};

struct LoomContext {
    OpsetRegistry opset;
    KernelRegistry kernels;
    std::string target_arch = "gfx1201";
    int device_index = 0;
    std::string last_error;
    EagerRunner eager;

    explicit LoomContext(std::string arch = "gfx1201", int dev_idx = 0)
        : target_arch(std::move(arch)), device_index(dev_idx), eager(opset, kernels, target_arch) {}
};

} // namespace loom
