#include "loom/loom.h"
#include "loom/graph.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

struct loom_context {
    loom::LoomContext core;
    explicit loom_context(std::string arch, int dev_idx) : core(std::move(arch), dev_idx) {}
};

struct loom_graph_builder {
    loom_context* ctx = nullptr;
    loom::GraphBuilder builder;
    loom_graph_builder(loom_context* c, std::string domain, uint32_t opset_version)
        : ctx(c), builder(c->core.opset, std::move(domain), opset_version) {}
};

struct loom_graph {
    loom_context* ctx = nullptr;
    loom::Graph graph;
};

struct loom_executable {
    loom_context* ctx = nullptr;
    loom::Executable exec;
};

struct loom_bindings {
    loom_context* ctx = nullptr;
    loom::Bindings bindings;
    explicit loom_bindings(loom_executable* e) : ctx(e->ctx), bindings(e->exec) {}
};

namespace {

size_t write_c_string(const std::string& text, char* buf, size_t cap) {
    if (buf && cap > 0) {
        const size_t n = std::min(text.size(), cap - 1);
        if (n > 0) std::memcpy(buf, text.data(), n);
        buf[n] = '\0';
    }
    return text.size();
}

loom_status_t to_c_status(loom::StatusCode c) {
    return static_cast<loom_status_t>(c);
}

loom_status_t record(loom_context* ctx, const loom::Status& st) {
    if (ctx) {
        ctx->core.last_error = st.is_ok() ? std::string{} : st.message;
    }
    return to_c_status(st.code);
}

loom::Status convert_tensor_desc(const loom_tensor_desc_t* src, loom::TensorDesc& out) {
    if (!src) return loom::Status::error(loom::StatusCode::InvalidArg, "null loom_tensor_desc_t");
    if (src->struct_size < sizeof(loom_tensor_desc_t) || src->abi_version != LOOM_ABI_VERSION) {
        return loom::Status::error(loom::StatusCode::InvalidArg, "loom_tensor_desc_t ABI/size mismatch");
    }
    if (src->rank > LOOM_MAX_RANK) {
        return loom::Status::error(loom::StatusCode::InvalidArg, "tensor rank exceeds LOOM_MAX_RANK");
    }
    out = loom::TensorDesc{};
    out.dtype = static_cast<loom::DType>(src->dtype);
    out.layout = static_cast<loom::LayoutKind>(src->layout);
    out.rank = src->rank;
    out.align_bytes = src->align_bytes == 0 ? static_cast<uint32_t>(loom::kDefaultAlignment) : src->align_bytes;
    for (uint32_t i = 0; i < src->rank; ++i) {
        out.dims[i] = src->dims[i];
        out.strides[i] = src->strides[i];
    }
    out.ext = src->ext;
    if (out.layout == loom::LayoutKind::DenseContiguous) {
        out.fill_contiguous_strides();
    }
    if (!out.is_valid()) {
        return loom::Status::error(loom::StatusCode::InvalidArg, "invalid loom_tensor_desc_t fields");
    }
    return loom::Status::ok();
}

loom::Status convert_attrs(const loom_attr_t* arr, uint32_t count, loom::AttrMap& out) {
    out = loom::AttrMap{};
    if (count == 0) return loom::Status::ok();
    if (!arr) return loom::Status::error(loom::StatusCode::InvalidArg, "null attrs pointer with count > 0");
    for (uint32_t i = 0; i < count; ++i) {
        const loom_attr_t& a = arr[i];
        if (!a.name || a.name[0] == '\0') {
            return loom::Status::error(loom::StatusCode::InvalidArg, "attribute missing name");
        }
        switch (static_cast<loom_attr_type_t>(a.type)) {
        case LOOM_ATTR_I64:
            out.set(a.name, a.value.i64_val);
            break;
        case LOOM_ATTR_F64:
            out.set(a.name, a.value.f64_val);
            break;
        case LOOM_ATTR_BOOL:
            out.set(a.name, a.value.bool_val != 0);
            break;
        case LOOM_ATTR_I64_ARRAY:
            if (a.count > 0 && !a.value.i64_array) {
                return loom::Status::error(loom::StatusCode::InvalidArg, "null i64_array attribute");
            }
            out.set(a.name, std::vector<int64_t>(a.value.i64_array, a.value.i64_array + a.count));
            break;
        case LOOM_ATTR_STRING:
            out.set(a.name, std::string(a.value.str_val ? a.value.str_val : ""));
            break;
        default:
            return loom::Status::error(loom::StatusCode::InvalidArg, "unknown attribute type");
        }
    }
    return loom::Status::ok();
}

} // namespace

extern "C" {

loom_status_t loom_context_create(const loom_context_desc_t* desc, loom_context_t* out_ctx) {
    if (!out_ctx) return LOOM_STATUS_INVALID_ARG;
    *out_ctx = nullptr;
    try {
        std::string arch = "gfx1201";
        int32_t dev_idx = 0;
        if (desc) {
            if (desc->struct_size < sizeof(loom_context_desc_t) || desc->abi_version != LOOM_ABI_VERSION) {
                return LOOM_STATUS_INVALID_ARG;
            }
            if (desc->target_arch && desc->target_arch[0] != '\0') {
                arch = desc->target_arch;
            }
            dev_idx = desc->device_index;
        }
        auto ctx = std::make_unique<loom_context>(std::move(arch), dev_idx);
        if (loom::Status st = loom::register_core_opset_v1(ctx->core.opset); !st) {
            return to_c_status(st.code);
        }
        *out_ctx = ctx.release();
        return LOOM_STATUS_OK;
    } catch (const std::exception&) {
        return LOOM_STATUS_INTERNAL;
    }
}

void loom_context_destroy(loom_context_t ctx) {
    delete ctx;
}

const char* loom_context_last_error(loom_context_t ctx) {
    if (!ctx) return "";
    return ctx->core.last_error.c_str();
}

size_t loom_context_op_count(loom_context_t ctx) {
    if (!ctx) return 0;
    return ctx->core.opset.size();
}

const char* loom_context_op_name(loom_context_t ctx, size_t index, uint32_t* out_since_version) {
    if (!ctx || index >= ctx->core.opset.size()) return nullptr;
    const loom::OpSchema& s = ctx->core.opset.all()[index];
    if (out_since_version) *out_since_version = s.since_version;
    return s.name.c_str();
}

loom_status_t loom_context_load_dispatch_override(loom_context_t ctx, const char* path) {
    if (!ctx || !path) return LOOM_STATUS_INVALID_ARG;
    try {
        return record(ctx, ctx->core.kernels.load_dispatch_table(path));
    } catch (const std::exception& e) {
        ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

loom_status_t loom_eager_run(loom_context_t ctx, const loom_eager_desc_t* desc) {
    if (!ctx || !desc) return LOOM_STATUS_INVALID_ARG;
    if (desc->struct_size < sizeof(loom_eager_desc_t) || desc->abi_version != LOOM_ABI_VERSION) {
        return record(ctx, loom::Status::error(loom::StatusCode::InvalidArg, "loom_eager_desc_t ABI mismatch"));
    }
    if (!desc->op_name || desc->op_name[0] == '\0') {
        return record(ctx, loom::Status::error(loom::StatusCode::InvalidArg, "eager op_name required"));
    }
    try {
        loom::AttrMap attrs;
        if (loom::Status st = convert_attrs(desc->attrs, desc->attr_count, attrs); !st) {
            return record(ctx, st);
        }
        std::vector<loom::TensorDesc> in_descs(desc->input_count);
        for (uint32_t i = 0; i < desc->input_count; ++i) {
            if (loom::Status st = convert_tensor_desc(&desc->input_descs[i], in_descs[i]); !st) {
                return record(ctx, st);
            }
        }
        std::vector<loom::TensorDesc> out_descs(desc->output_count);
        for (uint32_t i = 0; i < desc->output_count; ++i) {
            if (loom::Status st = convert_tensor_desc(&desc->output_descs[i], out_descs[i]); !st) {
                return record(ctx, st);
            }
        }
        const std::string_view domain = (desc->domain && desc->domain[0] != '\0') ? desc->domain : "core";
        loom::Status st = ctx->core.eager.run_op(
            domain, desc->op_name, desc->opset_version,
            static_cast<loom::DeviceType>(desc->device),
            static_cast<loom::Backend>(desc->preferred_backend),
            attrs, in_descs, desc->input_ptrs, out_descs, desc->output_ptrs, desc->stream);
        return record(ctx, st);
    } catch (const std::exception& e) {
        ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

loom_status_t loom_graph_builder_create(loom_context_t ctx, const char* domain, uint32_t opset_version,
                                      loom_graph_builder_t* out_builder) {
    if (!ctx || !out_builder) return LOOM_STATUS_INVALID_ARG;
    *out_builder = nullptr;
    try {
        const std::string dom = (domain && domain[0] != '\0') ? domain : "core";
        const uint32_t ver = (opset_version == 0) ? ctx->core.opset.latest_version(dom) : opset_version;
        auto b = std::make_unique<loom_graph_builder>(ctx, dom, ver);
        *out_builder = b.release();
        return record(ctx, loom::Status::ok());
    } catch (const std::exception& e) {
        ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

void loom_graph_builder_destroy(loom_graph_builder_t builder) {
    delete builder;
}

loom_status_t loom_graph_builder_add_input(loom_graph_builder_t builder, const char* name,
                                         const loom_tensor_desc_t* desc, uint32_t* out_tensor_id) {
    if (!builder || !out_tensor_id) return LOOM_STATUS_INVALID_ARG;
    try {
        loom::TensorDesc td;
        if (loom::Status st = convert_tensor_desc(desc, td); !st) return record(builder->ctx, st);
        uint32_t tid = 0;
        loom::Status st = builder->builder.add_input(name ? name : "", td, tid);
        if (st) *out_tensor_id = tid;
        return record(builder->ctx, st);
    } catch (const std::exception& e) {
        builder->ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

loom_status_t loom_graph_builder_add_node(loom_graph_builder_t builder, const char* domain, const char* op_name,
                                        const uint32_t* input_ids, uint32_t input_count,
                                        uint32_t output_count,
                                        const loom_attr_t* attrs, uint32_t attr_count,
                                        const loom_tensor_desc_t* explicit_out_descs,
                                        uint32_t* out_tensor_ids) {
    if (!builder || !op_name) return LOOM_STATUS_INVALID_ARG;
    try {
        if (input_count > 0 && !input_ids) {
            return record(builder->ctx, loom::Status::error(loom::StatusCode::InvalidArg, "null input_ids"));
        }
        loom::AttrMap am;
        if (loom::Status st = convert_attrs(attrs, attr_count, am); !st) return record(builder->ctx, st);
        std::vector<uint32_t> ins(input_ids, input_ids + input_count);
        std::vector<loom::TensorDesc> explicit_outs;
        if (explicit_out_descs && output_count > 0) {
            explicit_outs.resize(output_count);
            for (uint32_t i = 0; i < output_count; ++i) {
                if (loom::Status st = convert_tensor_desc(&explicit_out_descs[i], explicit_outs[i]); !st) {
                    return record(builder->ctx, st);
                }
            }
        }
        std::vector<uint32_t> produced;
        loom::Status st = builder->builder.add_node(domain ? domain : "", op_name, ins, output_count,
                                                   am, explicit_outs, produced);
        if (st && out_tensor_ids) {
            for (size_t i = 0; i < produced.size(); ++i) out_tensor_ids[i] = produced[i];
        }
        return record(builder->ctx, st);
    } catch (const std::exception& e) {
        builder->ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

loom_status_t loom_graph_builder_mark_output(loom_graph_builder_t builder, uint32_t tensor_id, const char* name) {
    if (!builder) return LOOM_STATUS_INVALID_ARG;
    try {
        return record(builder->ctx, builder->builder.mark_output(tensor_id, name ? name : ""));
    } catch (const std::exception& e) {
        builder->ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

loom_status_t loom_graph_builder_finalize(loom_graph_builder_t builder, loom_graph_t* out_graph) {
    if (!builder || !out_graph) return LOOM_STATUS_INVALID_ARG;
    *out_graph = nullptr;
    try {
        auto g = std::make_unique<loom_graph>();
        g->ctx = builder->ctx;
        loom::Status st = builder->builder.finalize(g->graph);
        if (st) *out_graph = g.release();
        return record(builder->ctx, st);
    } catch (const std::exception& e) {
        builder->ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

void loom_graph_destroy(loom_graph_t graph) {
    delete graph;
}

uint32_t loom_graph_opset_version(loom_graph_t graph) {
    return graph ? graph->graph.opset_version : 0u;
}

size_t loom_graph_node_count(loom_graph_t graph) {
    return graph ? graph->graph.nodes.size() : 0u;
}

size_t loom_graph_input_count(loom_graph_t graph) {
    return graph ? graph->graph.input_ids.size() : 0u;
}

size_t loom_graph_output_count(loom_graph_t graph) {
    return graph ? graph->graph.output_ids.size() : 0u;
}

size_t loom_graph_dump(loom_graph_t graph, char* buf, size_t cap) {
    if (!graph) return 0u;
    try {
        return write_c_string(graph->graph.dump(), buf, cap);
    } catch (const std::exception&) {
        return 0u;
    }
}

loom_status_t loom_graph_compile(loom_context_t ctx, loom_graph_t graph, const loom_compile_options_t* opts,
                               loom_executable_t* out_exec) {
    if (!ctx || !graph || !out_exec) return LOOM_STATUS_INVALID_ARG;
    *out_exec = nullptr;
    try {
        loom::CompileOptions copts;
        copts.target_arch = ctx->core.target_arch;
        if (opts) {
            if (opts->struct_size < sizeof(loom_compile_options_t) || opts->abi_version != LOOM_ABI_VERSION) {
                return record(ctx, loom::Status::error(loom::StatusCode::InvalidArg,
                                                      "loom_compile_options_t ABI mismatch"));
            }
            copts.device = static_cast<loom::DeviceType>(opts->device);
            copts.preferred_backend = static_cast<loom::Backend>(opts->preferred_backend);
            copts.enable_hip_graph = opts->enable_hip_graph != 0;
            copts.arena_alignment = opts->arena_alignment == 0 ? loom::kDefaultAlignment : opts->arena_alignment;
            copts.event_timeout_ms = opts->event_timeout_ms == 0 ? 30000 : opts->event_timeout_ms;
        }
        auto exec = std::make_unique<loom_executable>();
        exec->ctx = ctx;
        loom::Status st = loom::Executable::compile(graph->graph, ctx->core.opset, ctx->core.kernels,
                                                  copts, exec->exec);
        if (st) *out_exec = exec.release();
        return record(ctx, st);
    } catch (const std::exception& e) {
        ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

void loom_exec_destroy(loom_executable_t exec) {
    delete exec;
}

size_t loom_exec_arena_bytes(loom_executable_t exec) {
    return exec ? exec->exec.arena_bytes() : 0u;
}

size_t loom_exec_workspace_bytes(loom_executable_t exec) {
    return exec ? exec->exec.workspace_bytes() : 0u;
}

size_t loom_exec_node_count(loom_executable_t exec) {
    return exec ? exec->exec.node_count() : 0u;
}

uint32_t loom_exec_hip_graph_eligible(loom_executable_t exec) {
    return (exec && exec->exec.hip_graph_eligible()) ? 1u : 0u;
}

uint32_t loom_exec_hip_graph_captured(loom_executable_t exec) {
    return (exec && exec->exec.hip_graph_captured()) ? 1u : 0u;
}

size_t loom_exec_dump(loom_executable_t exec, char* buf, size_t cap) {
    if (!exec) return 0u;
    try {
        return write_c_string(exec->exec.dump(), buf, cap);
    } catch (const std::exception&) {
        return 0u;
    }
}

loom_status_t loom_bindings_create(loom_executable_t exec, loom_bindings_t* out_bindings) {
    if (!exec || !out_bindings) return LOOM_STATUS_INVALID_ARG;
    *out_bindings = nullptr;
    try {
        auto b = std::make_unique<loom_bindings>(exec);
        *out_bindings = b.release();
        return record(exec->ctx, loom::Status::ok());
    } catch (const std::exception& e) {
        exec->ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

void loom_bindings_destroy(loom_bindings_t bindings) {
    delete bindings;
}

loom_status_t loom_bindings_set_input(loom_bindings_t bindings, uint32_t input_index, void* ptr) {
    if (!bindings) return LOOM_STATUS_INVALID_ARG;
    return record(bindings->ctx, bindings->bindings.set_input(input_index, ptr));
}

loom_status_t loom_bindings_set_output(loom_bindings_t bindings, uint32_t output_index, void* ptr) {
    if (!bindings) return LOOM_STATUS_INVALID_ARG;
    return record(bindings->ctx, bindings->bindings.set_output(output_index, ptr));
}

loom_status_t loom_exec_capture(loom_executable_t exec, loom_bindings_t bindings, void* stream) {
    if (!exec || !bindings) return LOOM_STATUS_INVALID_ARG;
    try {
        return record(exec->ctx, exec->exec.capture(bindings->bindings, stream));
    } catch (const std::exception& e) {
        exec->ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

loom_status_t loom_exec_run(loom_executable_t exec, loom_bindings_t bindings, void* stream) {
    if (!exec || !bindings) return LOOM_STATUS_INVALID_ARG;
    try {
        return record(exec->ctx, exec->exec.run(bindings->bindings, stream));
    } catch (const std::exception& e) {
        exec->ctx->core.last_error = e.what();
        return LOOM_STATUS_INTERNAL;
    }
}

} // extern "C"
