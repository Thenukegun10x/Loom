#include "loom/opset.hpp"

#include <string>

namespace loom {

namespace {

Status check_same_shape_dtype(const OpCallView& call, const char* op_label, bool check_outputs) {
    const TensorDesc& a = call.inputs[0];
    for (size_t i = 1; i < call.inputs.size(); ++i) {
        if (!a.same_shape_and_dtype(call.inputs[i])) {
            return Status::error(StatusCode::VerifyFailed,
                                 std::string(op_label) + ": input shapes/dtypes must match");
        }
    }
    if (check_outputs && !call.explicit_outputs.empty()) {
        if (!a.same_shape_and_dtype(call.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed,
                                 std::string(op_label) + ": output shape/dtype must match input");
        }
    }
    return Status::ok();
}

Status infer_unary_like_input0(const OpCallView& call, std::vector<TensorDesc>& out) {
    out.clear();
    out.push_back(TensorDesc::make_dense_vec(
        call.inputs[0].dtype,
        std::vector<int64_t>(call.inputs[0].dims.begin(), call.inputs[0].dims.begin() + call.inputs[0].rank),
        call.inputs[0].align_bytes));
    return Status::ok();
}

Status infer_linear(const OpCallView& call, std::vector<TensorDesc>& out) {
    const TensorDesc& x = call.inputs[0];
    const TensorDesc& w = call.inputs[1];
    const bool trans_b = call.attrs.get_bool("trans_b", true);
    const int64_t n = trans_b ? w.dims[0] : w.dims[1];
    std::vector<int64_t> shape;
    shape.reserve(x.rank);
    for (uint32_t i = 0; i + 1 < x.rank; ++i) shape.push_back(x.dims[i]);
    shape.push_back(n);

    const DType out_dt = (x.dtype == DType::INT8) ? DType::INT32 : x.dtype;
    out.clear();
    out.push_back(TensorDesc::make_dense_vec(out_dt, shape));
    return Status::ok();
}

} // namespace

Status register_core_opset_v1(OpsetRegistry& registry) {
    constexpr uint32_t kLinearInDTypes = kFloatDTypes | dtype_bit(DType::INT8);
    constexpr uint32_t kLinearOutDTypes = kFloatDTypes | dtype_bit(DType::INT32);

    auto reg = [&](OpSchema s) -> Status { return registry.register_op(std::move(s)); };

    // 1. copy
    {
        OpSchema s;
        s.domain = "core";
        s.name = "copy";
        s.since_version = 1;
        s.min_inputs = 1; s.max_inputs = 1;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x", kAllDenseDTypes, false}};
        s.outputs = {{"y", kAllDenseDTypes, false}};
        s.verify = [](const OpCallView& c) { return check_same_shape_dtype(c, "core.copy@v1", true); };
        s.infer_outputs = infer_unary_like_input0;
        if (Status st = reg(std::move(s)); !st) return st;
    }

    // 2. cast
    {
        OpSchema s;
        s.domain = "core";
        s.name = "cast";
        s.since_version = 1;
        s.min_inputs = 1; s.max_inputs = 1;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x", kAllDenseDTypes, false}};
        s.outputs = {{"y", kAllDenseDTypes, false}};
        s.attrs = {{"to_dtype", AttrKind::String, true, false, {}}};
        s.verify = [](const OpCallView& c) {
            DType dst = DType::Invalid;
            if (!dtype_from_name(c.attrs.get_string("to_dtype"), dst)) {
                return Status::error(StatusCode::VerifyFailed, "core.cast@v1: invalid to_dtype");
            }
            if (!c.explicit_outputs.empty()) {
                if (!c.inputs[0].same_shape(c.explicit_outputs[0]) || c.explicit_outputs[0].dtype != dst) {
                    return Status::error(StatusCode::VerifyFailed, "core.cast@v1: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            DType dst = DType::Invalid;
            if (!dtype_from_name(c.attrs.get_string("to_dtype"), dst)) {
                return Status::error(StatusCode::VerifyFailed, "core.cast@v1: invalid to_dtype");
            }
            std::vector<int64_t> shape(c.inputs[0].dims.begin(), c.inputs[0].dims.begin() + c.inputs[0].rank);
            out.clear();
            out.push_back(TensorDesc::make_dense_vec(dst, shape));
            return Status::ok();
        };
        if (Status st = reg(std::move(s)); !st) return st;
    }

    // 3. add (in-place alias candidate: a -> y)
    {
        OpSchema s;
        s.domain = "core";
        s.name = "add";
        s.since_version = 1;
        s.min_inputs = 2; s.max_inputs = 2;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"a", kAllDenseDTypes, false}, {"b", kAllDenseDTypes, false}};
        s.outputs = {{"y", kAllDenseDTypes, false}};
        s.aliasing_hints = {{0, 0}};
        s.verify = [](const OpCallView& c) { return check_same_shape_dtype(c, "core.add@v1", true); };
        s.infer_outputs = infer_unary_like_input0;
        if (Status st = reg(std::move(s)); !st) return st;
    }

    // 4. mul (in-place alias candidate: a -> y)
    {
        OpSchema s;
        s.domain = "core";
        s.name = "mul";
        s.since_version = 1;
        s.min_inputs = 2; s.max_inputs = 2;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"a", kAllDenseDTypes, false}, {"b", kAllDenseDTypes, false}};
        s.outputs = {{"y", kAllDenseDTypes, false}};
        s.aliasing_hints = {{0, 0}};
        s.verify = [](const OpCallView& c) { return check_same_shape_dtype(c, "core.mul@v1", true); };
        s.infer_outputs = infer_unary_like_input0;
        if (Status st = reg(std::move(s)); !st) return st;
    }

    // 5. silu_mul (fused SwiGLU)
    {
        OpSchema s;
        s.domain = "core";
        s.name = "silu_mul";
        s.since_version = 1;
        s.min_inputs = 2; s.max_inputs = 2;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"gate", kFloatDTypes, false}, {"up", kFloatDTypes, false}};
        s.outputs = {{"y", kFloatDTypes, false}};
        s.aliasing_hints = {{0, 0}};
        s.verify = [](const OpCallView& c) { return check_same_shape_dtype(c, "core.silu_mul@v1", true); };
        s.infer_outputs = infer_unary_like_input0;
        if (Status st = reg(std::move(s)); !st) return st;
    }

    // 6. rmsnorm
    {
        OpSchema s;
        s.domain = "core";
        s.name = "rmsnorm";
        s.since_version = 1;
        s.min_inputs = 2; s.max_inputs = 2;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x", kFloatDTypes, false}, {"weight", kFloatDTypes, false}};
        s.outputs = {{"y", kFloatDTypes, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6},
                   {"centered", AttrKind::Bool, false, true, false}};
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            if (x.rank < 1 || w.rank != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm@v1: x rank>=1 and weight rank==1 required");
            }
            if (x.dims[x.rank - 1] != w.dims[0] || x.dtype != w.dtype) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm@v1: weight dim/dtype must match x last dim");
            }
            if (c.attrs.get_f64("eps", 1e-6) <= 0.0) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm@v1: eps must be > 0");
            }
            if (!c.explicit_outputs.empty() && !x.same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm@v1: output must match x");
            }
            return Status::ok();
        };
        s.infer_outputs = infer_unary_like_input0;
        if (Status st = reg(std::move(s)); !st) return st;
    }

    // 7. linear (2D/3D matmul with optional bias)
    {
        OpSchema s;
        s.domain = "core";
        s.name = "linear";
        s.since_version = 1;
        s.min_inputs = 2; s.max_inputs = 3;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", kLinearInDTypes, false},
            {"weight", kLinearInDTypes, false},
            {"bias", kLinearOutDTypes, true},
        };
        s.outputs = {{"y", kLinearOutDTypes, false}};
        s.attrs = {{"trans_b", AttrKind::Bool, false, true, true}};
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            if (x.rank < 2 || x.rank > 3 || w.rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.linear@v1: x rank must be 2 or 3, weight rank 2");
            }
            if (x.dtype != w.dtype) {
                return Status::error(StatusCode::VerifyFailed, "core.linear@v1: x and weight dtypes must match");
            }
            const bool trans_b = c.attrs.get_bool("trans_b", true);
            const int64_t k_x = x.dims[x.rank - 1];
            const int64_t k_w = trans_b ? w.dims[1] : w.dims[0];
            const int64_t n_w = trans_b ? w.dims[0] : w.dims[1];
            if (k_x != k_w) {
                return Status::error(StatusCode::VerifyFailed, "core.linear@v1: K dimension mismatch");
            }
            const DType expected_out = (x.dtype == DType::INT8) ? DType::INT32 : x.dtype;
            if (c.inputs.size() == 3) {
                const TensorDesc& b = c.inputs[2];
                if (b.rank != 1 || b.dims[0] != n_w || b.dtype != expected_out) {
                    return Status::error(StatusCode::VerifyFailed, "core.linear@v1: bias shape/dtype mismatch");
                }
            }
            if (!c.explicit_outputs.empty()) {
                std::vector<TensorDesc> inferred;
                Status st = infer_linear(c, inferred);
                if (!st) return st;
                if (!inferred[0].same_shape_and_dtype(c.explicit_outputs[0])) {
                    return Status::error(StatusCode::VerifyFailed, "core.linear@v1: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = infer_linear;
        if (Status st = reg(std::move(s)); !st) return st;
    }

    // 8. rope (device pos_ids keeps shapes static)
    {
        OpSchema s;
        s.domain = "core";
        s.name = "rope";
        s.since_version = 1;
        s.min_inputs = 5; s.max_inputs = 5;
        s.min_outputs = 2; s.max_outputs = 2;
        s.inputs = {
            {"q", kFloatDTypes, false},
            {"k", kFloatDTypes, false},
            {"cos", kFloatDTypes, false},
            {"sin", kFloatDTypes, false},
            {"pos_ids", dtype_bit(DType::INT32), false},
        };
        s.outputs = {{"q_out", kFloatDTypes, false}, {"k_out", kFloatDTypes, false}};
        s.attrs = {
            {"head_dim", AttrKind::I64, true, false, {}},
            {"interleaved", AttrKind::Bool, false, true, false},
        };
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& k = c.inputs[1];
            const TensorDesc& cos_t = c.inputs[2];
            const TensorDesc& sin_t = c.inputs[3];
            const int64_t head_dim = c.attrs.get_i64("head_dim", 0);
            if (head_dim <= 0 || (head_dim % 2) != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.rope@v1: head_dim must be positive even");
            }
            if (q.rank != 3 || k.rank != 3 || q.dims[0] != k.dims[0] || q.dims[2] != head_dim || k.dims[2] != head_dim) {
                return Status::error(StatusCode::VerifyFailed, "core.rope@v1: q/k must be [tokens, heads, head_dim]");
            }
            if (q.dtype != k.dtype || cos_t.dtype != q.dtype || sin_t.dtype != q.dtype) {
                return Status::error(StatusCode::VerifyFailed, "core.rope@v1: q/k/cos/sin dtypes must match");
            }
            if (!cos_t.same_shape(sin_t) || cos_t.rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.rope@v1: cos/sin must share rank-2 shape");
            }
            if (c.inputs[4].rank != 1 || c.inputs[4].dims[0] != q.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.rope@v1: pos_ids must be [tokens]");
            }
            if (!c.explicit_outputs.empty()) {
                if (!q.same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !k.same_shape_and_dtype(c.explicit_outputs[1])) {
                    return Status::error(StatusCode::VerifyFailed, "core.rope@v1: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(c.inputs[0]);
            out.push_back(c.inputs[1]);
            out[0].fill_contiguous_strides();
            out[1].fill_contiguous_strides();
            return Status::ok();
        };
        if (Status st = reg(std::move(s)); !st) return st;
    }

    // 9. sdpa (dense scaled dot-product attention, optional mask and device seq_len)
    {
        OpSchema s;
        s.domain = "core";
        s.name = "sdpa";
        s.since_version = 1;
        s.min_inputs = 3; s.max_inputs = 5;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"q", kFloatDTypes, false},
            {"k", kFloatDTypes, false},
            {"v", kFloatDTypes, false},
            {"attn_mask", kFloatDTypes, true},
            {"seq_len", dtype_bit(DType::INT32), true},
        };
        s.outputs = {{"y", kFloatDTypes, false}};
        s.attrs = {
            {"scale", AttrKind::F64, false, true, 0.0},
            {"causal", AttrKind::Bool, false, true, true},
        };
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& k = c.inputs[1];
            const TensorDesc& v = c.inputs[2];
            if (q.rank != 3 || k.rank != 3 || v.rank != 3) {
                return Status::error(StatusCode::VerifyFailed, "core.sdpa@v1: q/k/v must be [tokens, heads, head_dim]");
            }
            if (q.dtype != k.dtype || q.dtype != v.dtype) {
                return Status::error(StatusCode::VerifyFailed, "core.sdpa@v1: q/k/v dtypes must match");
            }
            if (k.dims[0] != v.dims[0] || k.dims[1] != v.dims[1] || q.dims[2] != k.dims[2] || k.dims[2] != v.dims[2]) {
                return Status::error(StatusCode::VerifyFailed, "core.sdpa@v1: q/k/v head/seq shape mismatch");
            }
            if ((q.dims[1] % k.dims[1]) != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.sdpa@v1: q heads must be divisible by kv heads");
            }
            if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.sdpa@v1: output must match q");
            }
            return Status::ok();
        };
        s.infer_outputs = infer_unary_like_input0;
        if (Status st = reg(std::move(s)); !st) return st;
    }

    return Status::ok();
}

} // namespace loom
