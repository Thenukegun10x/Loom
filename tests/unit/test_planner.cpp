#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "test_framework.hpp"

using namespace loom;

int main() {
    OpsetRegistry reg;
    CHECK(register_core_opset_v1(reg).is_ok());

    // 1. Sequential chain of 5 intermediates of 1024 bytes each.
    //    With add aliasing (a->y) and interval reuse, arena stays 1024 bytes (aligned to 256).
    {
        GraphBuilder gb(reg, "core", 1);
        uint32_t x = 0, bias = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {256}), x).is_ok());
        CHECK(gb.add_input("b", TensorDesc::make_dense(DType::FP32, {256}), bias).is_ok());

        std::vector<uint32_t> t1, t2, t3, t4, y;
        CHECK(gb.add_node("core", "add", {x, bias}, 1, {}, {}, t1).is_ok());
        CHECK(gb.add_node("core", "add", {t1[0], bias}, 1, {}, {}, t2).is_ok());
        CHECK(gb.add_node("core", "add", {t2[0], bias}, 1, {}, {}, t3).is_ok());
        CHECK(gb.add_node("core", "add", {t3[0], bias}, 1, {}, {}, t4).is_ok());
        CHECK(gb.add_node("core", "add", {t4[0], bias}, 1, {}, {}, y).is_ok());
        CHECK(gb.mark_output(y[0]).is_ok());

        Graph g;
        CHECK(gb.finalize(g).is_ok());
        ArenaPlan plan;
        std::vector<uint32_t> topo = {0, 1, 2, 3, 4};
        std::vector<size_t> ws = {0, 512, 2048, 256, 0};
        CHECK(build_arena_plan(g, reg, topo, ws, 256, plan).is_ok());
        CHECK(verify_arena_plan(plan).is_ok());

        // External inputs/outputs never get arena offsets.
        CHECK(plan.tensor_offsets[x] == ArenaPlan::kNoOffset);
        CHECK(plan.tensor_offsets[bias] == ArenaPlan::kNoOffset);
        CHECK(plan.tensor_offsets[y[0]] == ArenaPlan::kNoOffset);

        // t1..t4 all alias to the same root offset 0.
        CHECK(plan.tensor_offsets[t1[0]] == 0);
        CHECK(plan.tensor_offsets[t2[0]] == 0);
        CHECK(plan.tensor_offsets[t3[0]] == 0);
        CHECK(plan.tensor_offsets[t4[0]] == 0);
        CHECK(plan.total_arena_bytes == 1024);
        CHECK(plan.max_workspace_bytes == 2048);
    }

    // 2. Aliasing safety: if t1 is ALSO consumed later, t2 must NOT overwrite t1.
    //    AND t3 (produced after t1 dies) MUST safely reuse t1's offset.
    {
        GraphBuilder gb(reg, "core", 1);
        uint32_t x = 0, w = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {256}), x).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(DType::FP32, {256}), w).is_ok());

        std::vector<uint32_t> t1, t2, t3, t4, y;
        CHECK(gb.add_node("core", "copy", {x}, 1, {}, {}, t1).is_ok());      // step 0: def t1
        CHECK(gb.add_node("core", "add", {t1[0], w}, 1, {}, {}, t2).is_ok());  // step 1: uses t1 (still live!), def t2
        CHECK(gb.add_node("core", "mul", {t2[0], w}, 1, {}, {}, t3).is_ok());  // step 2: t2 dies -> alias ok, def t3
        CHECK(gb.add_node("core", "add", {t3[0], t1[0]}, 1, {}, {}, t4).is_ok()); // step 3: both t1 & t3 live & used
        CHECK(gb.add_node("core", "copy", {t4[0]}, 1, {}, {}, y).is_ok());     // step 4: output
        CHECK(gb.mark_output(y[0]).is_ok());

        Graph g;
        CHECK(gb.finalize(g).is_ok());
        ArenaPlan plan;
        std::vector<uint32_t> topo = {0, 1, 2, 3, 4};
        CHECK(build_arena_plan(g, reg, topo, {}, 256, plan).is_ok());
        CHECK(verify_arena_plan(plan).is_ok());

        // t1 and t2 overlap; t1 and t3 overlap -> offsets must differ by >= 1024.
        CHECK(plan.tensor_offsets[t1[0]] != plan.tensor_offsets[t2[0]]);
        CHECK(plan.tensor_offsets[t1[0]] != plan.tensor_offsets[t3[0]]);
        CHECK((plan.tensor_offsets[t1[0]] % 256) == 0);
        CHECK((plan.tensor_offsets[t2[0]] % 256) == 0);
        // t3 safely aliased t2.
        CHECK(plan.tensor_offsets[t3[0]] == plan.tensor_offsets[t2[0]]);
        // Total arena is 2048 (not 4096).
        CHECK(plan.total_arena_bytes == 2048);

        // Determinism check: repeated plan yields identical offsets.
        ArenaPlan plan2;
        CHECK(build_arena_plan(g, reg, topo, {}, 256, plan2).is_ok());
        CHECK(plan2.total_arena_bytes == plan.total_arena_bytes);
        CHECK(plan2.tensor_offsets == plan.tensor_offsets);
    }

    // 3. Odd-sized tensor alignment (100 bytes rounded to 256).
    {
        GraphBuilder gb(reg, "core", 1);
        uint32_t x = 0, w = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {25}), x).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(DType::FP32, {25}), w).is_ok());
        std::vector<uint32_t> a, b, y;
        CHECK(gb.add_node("core", "copy", {x}, 1, {}, {}, a).is_ok());
        CHECK(gb.add_node("core", "copy", {w}, 1, {}, {}, b).is_ok());
        CHECK(gb.add_node("core", "add", {a[0], b[0]}, 1, {}, {}, y).is_ok());
        CHECK(gb.mark_output(y[0]).is_ok());
        Graph g;
        CHECK(gb.finalize(g).is_ok());
        ArenaPlan plan;
        CHECK(build_arena_plan(g, reg, {0, 1, 2}, {}, 256, plan).is_ok());
        CHECK((plan.tensor_offsets[a[0]] % 256) == 0);
        CHECK((plan.tensor_offsets[b[0]] % 256) == 0);
        CHECK(plan.total_arena_bytes == 512);
    }

    TEST_MAIN_END();
}
