/* Pure C99 stable ABI for the inference engine.
 * No C++, STL, or HIP headers are exposed here.
 */
#ifndef LOOM_C_API_H
#define LOOM_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_ABI_VERSION 1u
#define LOOM_MAX_RANK    8u

typedef struct loom_context*       loom_context_t;
typedef struct loom_graph_builder* loom_graph_builder_t;
typedef struct loom_graph*         loom_graph_t;
typedef struct loom_executable*    loom_executable_t;
typedef struct loom_bindings*      loom_bindings_t;

typedef enum loom_status {
    LOOM_STATUS_OK            = 0,
    LOOM_STATUS_INVALID_ARG   = 1,
    LOOM_STATUS_NOT_FOUND     = 2,
    LOOM_STATUS_UNSUPPORTED   = 3,
    LOOM_STATUS_VERIFY_FAILED = 4,
    LOOM_STATUS_GRAPH_ERROR   = 5,
    LOOM_STATUS_OUT_OF_MEMORY = 6,
    LOOM_STATUS_BACKEND_ERROR = 7,
    LOOM_STATUS_INTERNAL      = 8
} loom_status_t;

typedef enum loom_dtype {
    LOOM_DTYPE_INVALID    = 0,
    LOOM_DTYPE_FP32       = 1,
    LOOM_DTYPE_FP16       = 2,
    LOOM_DTYPE_BF16       = 3,
    LOOM_DTYPE_INT8       = 4,
    LOOM_DTYPE_INT32      = 5,
    LOOM_DTYPE_INT4_SYM_G = 102
} loom_dtype_t;

typedef enum loom_layout_kind {
    LOOM_LAYOUT_DENSE_CONTIGUOUS   = 0,
    LOOM_LAYOUT_STRIDED            = 1,
    LOOM_LAYOUT_PACKED_I4_NIBBLE_K = 100
} loom_layout_kind_t;

typedef enum loom_device_type {
    LOOM_DEVICE_CPU = 0,
    LOOM_DEVICE_HIP = 1
} loom_device_type_t;

typedef enum loom_backend {
    LOOM_BACKEND_AUTO    = 0,
    LOOM_BACKEND_FLYDSL  = 1,
    LOOM_BACKEND_HIP     = 2,
    LOOM_BACKEND_CPU_REF = 3
} loom_backend_t;

typedef enum loom_attr_type {
    LOOM_ATTR_I64       = 1,
    LOOM_ATTR_F64       = 2,
    LOOM_ATTR_BOOL      = 3,
    LOOM_ATTR_I64_ARRAY = 4,
    LOOM_ATTR_STRING    = 5
} loom_attr_type_t;

typedef struct loom_tensor_desc {
    uint32_t    struct_size;
    uint32_t    abi_version;
    uint32_t    dtype;        /* loom_dtype_t */
    uint32_t    layout;       /* loom_layout_kind_t */
    uint32_t    rank;
    uint32_t    align_bytes;  /* 0 defaults to 256 */
    int64_t     dims[LOOM_MAX_RANK];
    int64_t     strides[LOOM_MAX_RANK];
    const void* ext;          /* reserved (must be NULL in v1) */
} loom_tensor_desc_t;

typedef struct loom_attr {
    const char* name;
    uint32_t    type;         /* loom_attr_type_t */
    uint32_t    count;        /* element count for LOOM_ATTR_I64_ARRAY */
    union {
        int64_t        i64_val;
        double         f64_val;
        int32_t        bool_val;
        const int64_t* i64_array;
        const char*    str_val;
    } value;
} loom_attr_t;

typedef struct loom_context_desc {
    uint32_t    struct_size;
    uint32_t    abi_version;
    const char* target_arch;  /* e.g. "gfx1201", NULL defaults to "gfx1201" */
    int32_t     device_index; /* HIP device index when using LOOM_DEVICE_HIP */
    uint32_t    enable_hip_init; /* 0 = lazy / CPU-safe context */
} loom_context_desc_t;

typedef struct loom_compile_options {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device;             /* loom_device_type_t */
    uint32_t preferred_backend;  /* loom_backend_t */
    uint32_t enable_hip_graph;   /* non-zero captures HIP Graph when eligible */
    uint32_t arena_alignment;    /* 0 defaults to 256 */
    int32_t  event_timeout_ms;   /* 0 defaults to 30000 */
} loom_compile_options_t;

typedef struct loom_eager_desc {
    uint32_t                 struct_size;
    uint32_t                 abi_version;
    const char*              domain;          /* NULL defaults to "core" */
    const char*              op_name;
    uint32_t                 opset_version;   /* 0 defaults to latest registered */
    uint32_t                 device;          /* loom_device_type_t */
    uint32_t                 preferred_backend; /* loom_backend_t */
    uint32_t                 attr_count;
    const loom_attr_t*        attrs;
    uint32_t                 input_count;
    const loom_tensor_desc_t* input_descs;
    void* const*             input_ptrs;
    uint32_t                 output_count;
    const loom_tensor_desc_t* output_descs;
    void* const*             output_ptrs;
    void*                    stream;          /* opaque hipStream_t, may be NULL */
} loom_eager_desc_t;

/* ---- Context & Opset ---- */
loom_status_t loom_context_create(const loom_context_desc_t* desc, loom_context_t* out_ctx);
void         loom_context_destroy(loom_context_t ctx);
const char*  loom_context_last_error(loom_context_t ctx);
size_t       loom_context_op_count(loom_context_t ctx);
const char*  loom_context_op_name(loom_context_t ctx, size_t index, uint32_t* out_since_version);
loom_status_t loom_context_load_dispatch_override(loom_context_t ctx, const char* path);

/* ---- Eager Single-Op Dispatch ---- */
loom_status_t loom_eager_run(loom_context_t ctx, const loom_eager_desc_t* desc);

/* ---- Graph Builder & Immutable Graph ---- */
loom_status_t loom_graph_builder_create(loom_context_t ctx, const char* domain, uint32_t opset_version,
                                      loom_graph_builder_t* out_builder);
void         loom_graph_builder_destroy(loom_graph_builder_t builder);

loom_status_t loom_graph_builder_add_input(loom_graph_builder_t builder, const char* name,
                                         const loom_tensor_desc_t* desc, uint32_t* out_tensor_id);
loom_status_t loom_graph_builder_add_node(loom_graph_builder_t builder, const char* domain, const char* op_name,
                                        const uint32_t* input_ids, uint32_t input_count,
                                        uint32_t output_count,
                                        const loom_attr_t* attrs, uint32_t attr_count,
                                        const loom_tensor_desc_t* explicit_out_descs, /* optional, may be NULL */
                                        uint32_t* out_tensor_ids);
loom_status_t loom_graph_builder_mark_output(loom_graph_builder_t builder, uint32_t tensor_id, const char* name);
loom_status_t loom_graph_builder_finalize(loom_graph_builder_t builder, loom_graph_t* out_graph);

void         loom_graph_destroy(loom_graph_t graph);
uint32_t     loom_graph_opset_version(loom_graph_t graph);
size_t       loom_graph_node_count(loom_graph_t graph);
size_t       loom_graph_input_count(loom_graph_t graph);
size_t       loom_graph_output_count(loom_graph_t graph);
/* Writes human-readable IR into buf (NUL-terminated if cap > 0).
 * Returns total required byte length excluding NUL terminator.
 */
size_t       loom_graph_dump(loom_graph_t graph, char* buf, size_t cap);

/* ---- Compiled Executable & Bindings ---- */
loom_status_t loom_graph_compile(loom_context_t ctx, loom_graph_t graph, const loom_compile_options_t* opts,
                               loom_executable_t* out_exec);
void         loom_exec_destroy(loom_executable_t exec);
size_t       loom_exec_arena_bytes(loom_executable_t exec);
size_t       loom_exec_workspace_bytes(loom_executable_t exec);
size_t       loom_exec_node_count(loom_executable_t exec);
uint32_t     loom_exec_hip_graph_eligible(loom_executable_t exec);
uint32_t     loom_exec_hip_graph_captured(loom_executable_t exec);
size_t       loom_exec_dump(loom_executable_t exec, char* buf, size_t cap);

loom_status_t loom_bindings_create(loom_executable_t exec, loom_bindings_t* out_bindings);
void         loom_bindings_destroy(loom_bindings_t bindings);
loom_status_t loom_bindings_set_input(loom_bindings_t bindings, uint32_t input_index, void* ptr);
loom_status_t loom_bindings_set_output(loom_bindings_t bindings, uint32_t output_index, void* ptr);

loom_status_t loom_exec_capture(loom_executable_t exec, loom_bindings_t bindings, void* stream);
loom_status_t loom_exec_run(loom_executable_t exec, loom_bindings_t bindings, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_C_API_H */
