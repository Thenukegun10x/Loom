#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "test_framework.hpp"

using namespace loom;

int main() {
    OpsetRegistry reg;
    CHECK(register_core_opset_v1(reg).is_ok());
    CHECK(reg.size() == 9);
    CHECK(reg.latest_version("core") == 1);

    // Verify immutability: re-registering core.rmsnorm@v1 must fail.
    {
        OpSchema dup;
        dup.domain = "core";
        dup.name = "rmsnorm";
        dup.since_version = 1;
        dup.min_inputs = 2; dup.max_inputs = 2;
        dup.min_outputs = 1; dup.max_outputs = 1;
        Status st = reg.register_op(dup);
        CHECK(!st.is_ok());
        CHECK(st.code == StatusCode::InvalidArg);
    }

    const OpSchema* rms_v1 = reg.resolve("core", "rmsnorm", 1);
    CHECK(rms_v1 != nullptr);
    CHECK(rms_v1->since_version == 1);
    const OpId rms_v1_id = rms_v1->id;

    // Additive opset v2: extend rmsnorm with optional attr and add moe_align.
    {
        OpSchema rms_v2 = *rms_v1;
        rms_v2.id = kInvalidOpId;
        rms_v2.since_version = 2;
        rms_v2.attrs.push_back({"weight_offset", AttrKind::F64, false, true, 0.0});
        CHECK(reg.register_op(std::move(rms_v2)).is_ok());

        OpSchema moe;
        moe.domain = "core";
        moe.name = "moe_align";
        moe.since_version = 2;
        moe.min_inputs = 1; moe.max_inputs = 1;
        moe.min_outputs = 2; moe.max_outputs = 2;
        moe.inputs = {{"topk_ids", dtype_bit(DType::INT32), false}};
        moe.outputs = {
            {"expert_offsets", dtype_bit(DType::INT32), false},
            {"overflow_flag", dtype_bit(DType::INT32), false},
        };
        moe.attrs = {{"num_experts", AttrKind::I64, true, false, {}}};
        moe.flags = OpFlags::Pure | OpFlags::HipGraphSafe | OpFlags::DataDependentTail;
        moe.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const int64_t e = c.attrs.get_i64("num_experts", 0);
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::INT32, {e + 1}));
            out.push_back(TensorDesc::make_dense(DType::INT32, {1}));
            return Status::ok();
        };
        CHECK(reg.register_op(std::move(moe)).is_ok());
    }

    CHECK(reg.latest_version("core") == 2);

    // v1 graph must still resolve rmsnorm@v1 (same OpId) and reject v2 attrs / v2 ops.
    {
        const OpSchema* r1 = reg.resolve("core", "rmsnorm", 1);
        const OpSchema* r2 = reg.resolve("core", "rmsnorm", 2);
        const OpSchema* r0 = reg.resolve("core", "rmsnorm", 0);
        CHECK(r1 != nullptr && r1->id == rms_v1_id && r1->since_version == 1);
        CHECK(r2 != nullptr && r2->id != rms_v1_id && r2->since_version == 2);
        CHECK(r0 != nullptr && r0->id == r2->id);
        CHECK(reg.resolve("core", "moe_align", 1) == nullptr);
        CHECK(reg.resolve("core", "moe_align", 2) != nullptr);

        GraphBuilder gb1(reg, "core", 1);
        uint32_t x = 0, w = 0;
        CHECK(gb1.add_input("x", TensorDesc::make_dense(DType::BF16, {4, 16}), x).is_ok());
        CHECK(gb1.add_input("w", TensorDesc::make_dense(DType::BF16, {16}), w).is_ok());

        AttrMap bad_v2_attr;
        bad_v2_attr.set("weight_offset", 1.0);
        std::vector<uint32_t> outs;
        CHECK(!gb1.add_node("core", "rmsnorm", {x, w}, 1, bad_v2_attr, {}, outs).is_ok());
        CHECK(!gb1.add_node("core", "moe_align", {x}, 2, {}, {}, outs).is_ok());

        CHECK(gb1.add_node("core", "rmsnorm", {x, w}, 1, {}, {}, outs).is_ok());
        CHECK(gb1.mark_output(outs[0], "y").is_ok());
        Graph g1;
        CHECK(gb1.finalize(g1).is_ok());
        CHECK(g1.opset_version == 1);
        CHECK(g1.nodes[0].op_id == rms_v1_id);
        CHECK(g1.nodes[0].since_version == 1);
    }

    // v2 graph accepts rmsnorm weight_offset and moe_align.
    {
        GraphBuilder gb2(reg, "core", 2);
        uint32_t x = 0, w = 0, ids = 0;
        CHECK(gb2.add_input("x", TensorDesc::make_dense(DType::FP16, {2, 8}), x).is_ok());
        CHECK(gb2.add_input("w", TensorDesc::make_dense(DType::FP16, {8}), w).is_ok());
        CHECK(gb2.add_input("ids", TensorDesc::make_dense(DType::INT32, {2, 4}), ids).is_ok());

        AttrMap rms_attr;
        rms_attr.set("weight_offset", 1.0);
        std::vector<uint32_t> y_rms;
        CHECK(gb2.add_node("core", "rmsnorm", {x, w}, 1, rms_attr, {}, y_rms).is_ok());

        AttrMap moe_attr;
        moe_attr.set("num_experts", int64_t{8});
        std::vector<uint32_t> moe_outs;
        CHECK(gb2.add_node("core", "moe_align", {ids}, 2, moe_attr, {}, moe_outs).is_ok());
        CHECK(gb2.mark_output(y_rms[0]).is_ok());
        CHECK(gb2.mark_output(moe_outs[0]).is_ok());
        CHECK(gb2.mark_output(moe_outs[1]).is_ok());

        Graph g2;
        CHECK(gb2.finalize(g2).is_ok());
        CHECK(g2.nodes[0].since_version == 2);
        CHECK(g2.nodes[1].since_version == 2);
        CHECK(g2.tensor(moe_outs[0])->desc.dims[0] == 9);
    }

    // TensorDesc rejects reserved ext pointer and validates dense byte_size.
    {
        TensorDesc bad = TensorDesc::make_dense(DType::FP32, {4, 4});
        int dummy = 0;
        bad.ext = &dummy;
        CHECK(!bad.is_valid());

        TensorDesc i8 = TensorDesc::make_dense(DType::INT8, {3, 5});
        size_t bytes = 0;
        CHECK(i8.byte_size(bytes).is_ok());
        CHECK(bytes == 15);
    }

    // Shape/dtype inference checks for linear (FP16 and INT8->INT32) and cast.
    {
        GraphBuilder gb(reg, "core", 1);
        uint32_t x = 0, w = 0, xi = 0, wi = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP16, {4, 8}), x).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(DType::FP16, {12, 8}), w).is_ok());
        CHECK(gb.add_input("xi", TensorDesc::make_dense(DType::INT8, {4, 8}), xi).is_ok());
        CHECK(gb.add_input("wi", TensorDesc::make_dense(DType::INT8, {12, 8}), wi).is_ok());

        std::vector<uint32_t> y1, y2, y3;
        CHECK(gb.add_node("core", "linear", {x, w}, 1, {}, {}, y1).is_ok());
        CHECK(gb.add_node("core", "linear", {xi, wi}, 1, {}, {}, y2).is_ok());

        AttrMap cast_attr;
        cast_attr.set("to_dtype", std::string("fp32"));
        CHECK(gb.add_node("core", "cast", {y1[0]}, 1, cast_attr, {}, y3).is_ok());

        CHECK(gb.mark_output(y2[0]).is_ok());
        CHECK(gb.mark_output(y3[0]).is_ok());
        Graph g;
        CHECK(gb.finalize(g).is_ok());
        CHECK(g.tensor(y1[0])->desc.dims[0] == 4 && g.tensor(y1[0])->desc.dims[1] == 12);
        CHECK(g.tensor(y1[0])->desc.dtype == DType::FP16);
        CHECK(g.tensor(y2[0])->desc.dtype == DType::INT32);
        CHECK(g.tensor(y3[0])->desc.dtype == DType::FP32);
    }

    TEST_MAIN_END();
}
