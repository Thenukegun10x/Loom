/* Compiled strictly as C99 to guarantee loom.h stays pure C. */
#include "loom/loom.h"

#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);    \
            failures++;                                                          \
        }                                                                        \
    } while (0)

int main(void) {
    loom_context_desc_t cdesc;
    memset(&cdesc, 0, sizeof(cdesc));
    cdesc.struct_size = (uint32_t)sizeof(cdesc);
    cdesc.abi_version = LOOM_ABI_VERSION;
    cdesc.target_arch = "gfx1201";

    /* ABI mismatch must be rejected cleanly. */
    cdesc.abi_version = 999u;
    loom_context_t bad_ctx = NULL;
    CHECK(loom_context_create(&cdesc, &bad_ctx) == LOOM_STATUS_INVALID_ARG);
    CHECK(bad_ctx == NULL);

    cdesc.abi_version = LOOM_ABI_VERSION;
    loom_context_t ctx = NULL;
    CHECK(loom_context_create(&cdesc, &ctx) == LOOM_STATUS_OK);
    CHECK(ctx != NULL);
    CHECK(loom_context_op_count(ctx) == 9u);

    uint32_t since = 0;
    const char* name0 = loom_context_op_name(ctx, 0, &since);
    CHECK(name0 != NULL && since == 1u);

    loom_graph_builder_t gb = NULL;
    CHECK(loom_graph_builder_create(ctx, "core", 1u, &gb) == LOOM_STATUS_OK);

    loom_tensor_desc_t tdesc;
    memset(&tdesc, 0, sizeof(tdesc));
    tdesc.struct_size = (uint32_t)sizeof(tdesc);
    tdesc.abi_version = LOOM_ABI_VERSION;
    tdesc.dtype = LOOM_DTYPE_FP16;
    tdesc.layout = LOOM_LAYOUT_DENSE_CONTIGUOUS;
    tdesc.rank = 2u;
    tdesc.dims[0] = 4;
    tdesc.dims[1] = 16;

    uint32_t a = 0, b = 0, y = 0;
    CHECK(loom_graph_builder_add_input(gb, "a", &tdesc, &a) == LOOM_STATUS_OK);
    CHECK(loom_graph_builder_add_input(gb, "b", &tdesc, &b) == LOOM_STATUS_OK);

    uint32_t ins[2] = {a, b};
    CHECK(loom_graph_builder_add_node(gb, "core", "add", ins, 2u, 1u, NULL, 0u, NULL, &y) == LOOM_STATUS_OK);
    CHECK(loom_graph_builder_mark_output(gb, y, "y") == LOOM_STATUS_OK);

    /* Unknown op returns NOT_FOUND and populates last_error. */
    CHECK(loom_graph_builder_add_node(gb, "core", "does_not_exist", ins, 2u, 1u, NULL, 0u, NULL, NULL) == LOOM_STATUS_NOT_FOUND);
    CHECK(strlen(loom_context_last_error(ctx)) > 0);

    loom_graph_t g = NULL;
    CHECK(loom_graph_builder_finalize(gb, &g) == LOOM_STATUS_OK);
    CHECK(loom_graph_opset_version(g) == 1u);
    CHECK(loom_graph_input_count(g) == 2u);
    CHECK(loom_graph_output_count(g) == 1u);
    CHECK(loom_graph_node_count(g) == 1u);

    char ir_buf[512];
    size_t ir_len = loom_graph_dump(g, NULL, 0);
    CHECK(ir_len > 0 && ir_len < sizeof(ir_buf));
    CHECK(loom_graph_dump(g, ir_buf, sizeof(ir_buf)) == ir_len);
    CHECK(strstr(ir_buf, "core.add@v1") != NULL);

    loom_graph_destroy(g);
    loom_graph_builder_destroy(gb);
    loom_context_destroy(ctx);

    if (failures != 0) {
        fprintf(stderr, "%d C ABI check(s) failed\n", failures);
        return 1;
    }
    printf("ALL C ABI CHECKS PASSED\n");
    return 0;
}
