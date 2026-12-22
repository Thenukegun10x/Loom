#pragma once

#include "loom/opset.hpp"
#include "loom/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace loom {

struct LaunchContext {
    void* stream = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    const TensorDesc* inputs = nullptr;
    uint32_t num_inputs = 0;
    const TensorDesc* outputs = nullptr;
    uint32_t num_outputs = 0;
    const AttrMap* attrs = nullptr;
    void* const* raw_args = nullptr;
};

// Flat buffer list: [input_0 .. input_{m-1}, output_0 .. output_{k-1}].
using KernelLaunchFn = Status (*)(void* const* buffers, const LaunchContext& ctx);

struct KernelMatchQuery {
    OpId op_id = kInvalidOpId;
    std::string_view arch;
    DeviceType device = DeviceType::Hip;
    Backend preferred_backend = Backend::Auto;
    const std::vector<TensorDesc>* inputs = nullptr;
    const std::vector<TensorDesc>* outputs = nullptr;
    const AttrMap* attrs = nullptr;
};

struct KernelEntry {
    OpId op_id = kInvalidOpId;
    std::string op_qualified_name; // e.g. "core.rmsnorm@v1"
    std::string variant_id;
    std::string arch = "any";      // e.g. "gfx1201", "cpu", "any"
    Backend backend = Backend::FlyDsl;
    DeviceType device = DeviceType::Hip;
    std::vector<DType> input_dtypes;  // Empty = wildcard
    std::vector<DType> output_dtypes; // Empty = wildcard
    bool hip_graph_safe = true;
    size_t workspace_bytes = 0;
    int priority = 0;
    std::function<bool(const KernelMatchQuery&)> predicate;
    std::function<size_t(const KernelMatchQuery&)> workspace_fn;
    KernelLaunchFn launch = nullptr;
    void (*init_module)() = nullptr;
    void (*unload_module)() = nullptr;
};

struct DispatchOverrideKey {
    std::string op_qualified_name;
    std::string dtypes_key;
    std::string shape_key;
    std::string attrs_key;
};

class DispatchTable {
public:
    void set_winner(const DispatchOverrideKey& key, std::string variant_id);
    std::string_view lookup(const KernelMatchQuery& query, std::string_view op_qualified_name) const;
    Status load_file(const std::string& path);
    size_t size() const { return entries_.size(); }

    static std::string make_dtypes_key(const std::vector<TensorDesc>& inputs,
                                       const std::vector<TensorDesc>& outputs);
    static std::string make_shape_key(const std::vector<TensorDesc>& inputs);

private:
    static std::string compose_key(std::string_view op_qname, std::string_view dtypes_key,
                                   std::string_view shape_key, std::string_view attrs_key);
    std::unordered_map<std::string, std::string> entries_;
};

class KernelRegistry {
public:
    KernelRegistry() = default;
    ~KernelRegistry();

    KernelRegistry(const KernelRegistry&) = delete;
    KernelRegistry& operator=(const KernelRegistry&) = delete;

    Status register_kernel(KernelEntry entry);
    void set_dispatch_table(DispatchTable table);
    Status load_dispatch_table(const std::string& path);
    const DispatchTable& dispatch_table() const { return dispatch_; }

    const KernelEntry* select(const KernelMatchQuery& query,
                              std::string_view op_qualified_name = {}) const;

    size_t size() const { return kernels_.size(); }
    void init_modules();
    void unload_modules();

private:
    bool matches(const KernelEntry& k, const KernelMatchQuery& q) const;

    std::vector<KernelEntry> kernels_;
    std::unordered_map<OpId, std::vector<size_t>> by_op_;
    DispatchTable dispatch_;
    bool modules_initialized_ = false;
};

} // namespace loom
