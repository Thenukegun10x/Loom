#include "loom/opset.hpp"

#include <limits>
#include <vector>

namespace loom {

Status register_core_opset_v2(OpsetRegistry& registry) {
    // Additive v2 op: zero-copy view reshape. Leaves core@v1 completely untouched.
    OpSchema s;
    s.domain = "core";
    s.name = "reshape";
    s.since_version = 2;
    s.min_inputs = 1;
    s.max_inputs = 1;
    s.min_outputs = 1;
    s.max_outputs = 1;
    s.inputs = {{"x", kAllDenseDTypes, false}};
    s.outputs = {{"y", kAllDenseDTypes, false}};
    s.attrs = {{"shape", AttrKind::I64Array, true, false, {}}};
    s.aliasing_hints = {{0, 0}};
    s.flags = OpFlags::Pure | OpFlags::HipGraphSafe | OpFlags::ViewAlias;

    auto compute_shape = [](const OpCallView& c, std::vector<int64_t>& out_shape) -> Status {
        const auto* target = c.attrs.get_i64_array("shape");
        if (!target || target->empty() || target->size() > kMaxRank) {
            return Status::error(StatusCode::VerifyFailed, "core.reshape@v2: invalid target shape");
        }
        size_t in_numel = 0;
        if (Status st = c.inputs[0].numel(in_numel); !st) return st;

        int64_t infer_idx = -1;
        size_t known_prod = 1;
        out_shape = *target;
        for (size_t i = 0; i < out_shape.size(); ++i) {
            const int64_t d = out_shape[i];
            if (d == -1) {
                if (infer_idx >= 0) {
                    return Status::error(StatusCode::VerifyFailed, "core.reshape@v2: multiple -1 dims");
                }
                infer_idx = static_cast<int64_t>(i);
            } else if (d <= 0) {
                return Status::error(StatusCode::VerifyFailed, "core.reshape@v2: dim must be > 0 or -1");
            } else {
                const size_t ud = static_cast<size_t>(d);
                if (known_prod > std::numeric_limits<size_t>::max() / ud) {
                    return Status::error(StatusCode::VerifyFailed, "core.reshape@v2: shape overflow");
                }
                known_prod *= ud;
            }
        }
        if (infer_idx >= 0) {
            if (known_prod == 0 || (in_numel % known_prod) != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.reshape@v2: incompatible -1 dim");
            }
            out_shape[static_cast<size_t>(infer_idx)] = static_cast<int64_t>(in_numel / known_prod);
        } else if (known_prod != in_numel) {
            return Status::error(StatusCode::VerifyFailed, "core.reshape@v2: element count mismatch");
        }
        return Status::ok();
    };

    s.verify = [compute_shape](const OpCallView& c) -> Status {
        std::vector<int64_t> shape;
        if (Status st = compute_shape(c, shape); !st) return st;
        if (!c.explicit_outputs.empty()) {
            const TensorDesc expected = TensorDesc::make_dense_vec(c.inputs[0].dtype, shape);
            if (!expected.same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.reshape@v2: output mismatch");
            }
        }
        return Status::ok();
    };
    s.infer_outputs = [compute_shape](const OpCallView& c, std::vector<TensorDesc>& out) -> Status {
        std::vector<int64_t> shape;
        if (Status st = compute_shape(c, shape); !st) return st;
        out.clear();
        out.push_back(TensorDesc::make_dense_vec(c.inputs[0].dtype, shape, c.inputs[0].align_bytes));
        return Status::ok();
    };

    if (Status st = registry.register_op(std::move(s)); !st) return st;

    // Additive v2 op: core.sdpa@v2 puts optional device-resident INT32 seq_len directly
    // at slot 3 (no dummy attn_mask placeholder), keeping core@v1 completely immutable.
    OpSchema sdpa2;
    sdpa2.domain = "core";
    sdpa2.name = "sdpa";
    sdpa2.since_version = 2;
    sdpa2.min_inputs = 3;
    sdpa2.max_inputs = 4;
    sdpa2.min_outputs = 1;
    sdpa2.max_outputs = 1;
    sdpa2.inputs = {
        {"q", kFloatDTypes, false},
        {"k", kFloatDTypes, false},
        {"v", kFloatDTypes, false},
        {"seq_len", dtype_bit(DType::INT32), true},
    };
    sdpa2.outputs = {{"y", kFloatDTypes, false}};
    sdpa2.attrs = {
        {"scale", AttrKind::F64, false, true, 0.0},
        {"causal", AttrKind::Bool, false, true, true},
    };
    sdpa2.verify = [](const OpCallView& c) {
        const TensorDesc& q = c.inputs[0];
        const TensorDesc& k = c.inputs[1];
        const TensorDesc& v = c.inputs[2];
        if (q.rank != 3 || k.rank != 3 || v.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa@v2: q/k/v must be [tokens, heads, head_dim]");
        }
        if (q.dtype != k.dtype || q.dtype != v.dtype) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa@v2: q/k/v dtypes must match");
        }
        if (k.dims[0] != v.dims[0] || k.dims[1] != v.dims[1] || q.dims[2] != k.dims[2] || k.dims[2] != v.dims[2]) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa@v2: q/k/v head/seq shape mismatch");
        }
        if ((q.dims[1] % k.dims[1]) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa@v2: q heads must be divisible by kv heads");
        }
        if (c.inputs.size() == 4) {
            const TensorDesc& sl = c.inputs[3];
            if (sl.dtype != DType::INT32 || sl.rank != 1 || sl.dims[0] != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.sdpa@v2: seq_len must be INT32[1]");
            }
        }
        if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa@v2: output must match q");
        }
        return Status::ok();
    };
    sdpa2.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense_vec(
            c.inputs[0].dtype,
            std::vector<int64_t>(c.inputs[0].dims.begin(), c.inputs[0].dims.begin() + c.inputs[0].rank),
            c.inputs[0].align_bytes));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(sdpa2)); !st) return st;

    // Additive v2 op: core.kv_append@v2 scatters k_new/v_new [M, HKV, D] into
    // caller-owned contiguous k_cache/v_cache [KV_CAP, HKV, D] using device-resident
    // INT32 pos_ids[M] (negative or >= KV_CAP slots are masked no-ops for padded buckets).
    OpSchema kva;
    kva.domain = "core";
    kva.name = "kv_append";
    kva.since_version = 2;
    kva.min_inputs = 5;
    kva.max_inputs = 5;
    kva.min_outputs = 0;
    kva.max_outputs = 0;
    kva.inputs = {
        {"k_new", kFloatDTypes, false, false},
        {"v_new", kFloatDTypes, false, false},
        {"k_cache", kFloatDTypes, false, true},
        {"v_cache", kFloatDTypes, false, true},
        {"pos_ids", dtype_bit(DType::INT32), false, false},
    };
    kva.flags = OpFlags::HipGraphSafe; // Not Pure: mutates k_cache/v_cache in-place.
    kva.verify = [](const OpCallView& c) {
        const TensorDesc& kn = c.inputs[0];
        const TensorDesc& vn = c.inputs[1];
        const TensorDesc& kc = c.inputs[2];
        const TensorDesc& vc = c.inputs[3];
        const TensorDesc& pos = c.inputs[4];
        if (kn.rank != 3 || vn.rank != 3 || kc.rank != 3 || vc.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append@v2: k/v tensors must be [tokens, kv_heads, head_dim]");
        }
        if (kn.dtype != vn.dtype || kn.dtype != kc.dtype || kn.dtype != vc.dtype) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append@v2: k/v dtypes must match");
        }
        if (!kn.same_shape(vn) || !kc.same_shape(vc)) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append@v2: k/v pair shapes must match");
        }
        if (kn.dims[1] != kc.dims[1] || kn.dims[2] != kc.dims[2]) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append@v2: kv_heads/head_dim mismatch with cache");
        }
        if (pos.dtype != DType::INT32 || pos.rank != 1 || pos.dims[0] != kn.dims[0]) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append@v2: pos_ids must be INT32[M]");
        }
        if (!c.explicit_outputs.empty()) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append@v2: expects 0 outputs");
        }
        return Status::ok();
    };
    kva.infer_outputs = [](const OpCallView&, std::vector<TensorDesc>& out) {
        out.clear();
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(kva)); !st) return st;

    // Additive v2 op: core.embedding@v2 gathers rows weight[V, H] via device INT32 token_ids[M].
    OpSchema emb;
    emb.domain = "core";
    emb.name = "embedding";
    emb.since_version = 2;
    emb.min_inputs = 2;
    emb.max_inputs = 2;
    emb.min_outputs = 1;
    emb.max_outputs = 1;
    emb.inputs = {
        {"weight", kFloatDTypes, false, false},
        {"token_ids", dtype_bit(DType::INT32), false, false},
    };
    emb.outputs = {{"y", kFloatDTypes, false, false}};
    emb.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    emb.verify = [](const OpCallView& c) {
        const TensorDesc& w = c.inputs[0];
        const TensorDesc& ids = c.inputs[1];
        if (w.rank != 2 || ids.rank != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.embedding@v2: weight must be [V, H] and token_ids [M]");
        }
        if (ids.dtype != DType::INT32) {
            return Status::error(StatusCode::VerifyFailed, "core.embedding@v2: token_ids must be INT32");
        }
        if (!c.explicit_outputs.empty()) {
            const TensorDesc expected = TensorDesc::make_dense(w.dtype, {ids.dims[0], w.dims[1]});
            if (!expected.same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.embedding@v2: output must be [M, H] matching weight dtype");
            }
        }
        return Status::ok();
    };
    emb.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(c.inputs[0].dtype, {c.inputs[1].dims[0], c.inputs[0].dims[1]}, c.inputs[0].align_bytes));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(emb)); !st) return st;

    // Additive v2 op: core.rope_kv_append@v2 fuses RoPE on Q/K with direct scatter-append
    // into caller-owned k_cache/v_cache (eliminates intermediate k_out and 1 launch/layer).
    OpSchema rkva;
    rkva.domain = "core";
    rkva.name = "rope_kv_append";
    rkva.since_version = 2;
    rkva.min_inputs = 8;
    rkva.max_inputs = 8;
    rkva.min_outputs = 1;
    rkva.max_outputs = 1;
    rkva.inputs = {
        {"q", kFloatDTypes, false, false},
        {"k", kFloatDTypes, false, false},
        {"v", kFloatDTypes, false, false},
        {"cos", kFloatDTypes, false, false},
        {"sin", kFloatDTypes, false, false},
        {"pos_ids", dtype_bit(DType::INT32), false, false},
        {"k_cache", kFloatDTypes, false, true},
        {"v_cache", kFloatDTypes, false, true},
    };
    rkva.outputs = {{"q_out", kFloatDTypes, false, false}};
    rkva.attrs = {
        {"head_dim", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"interleaved", AttrKind::Bool, false, true, false},
    };
    rkva.flags = OpFlags::HipGraphSafe; // Not Pure: mutates k_cache/v_cache in-place.
    rkva.verify = [](const OpCallView& c) {
        const TensorDesc& q = c.inputs[0];
        const TensorDesc& k = c.inputs[1];
        const TensorDesc& v = c.inputs[2];
        const TensorDesc& cs = c.inputs[3];
        const TensorDesc& sn = c.inputs[4];
        const TensorDesc& pos = c.inputs[5];
        const TensorDesc& kc = c.inputs[6];
        const TensorDesc& vc = c.inputs[7];
        if (q.rank != 3 || k.rank != 3 || v.rank != 3 || kc.rank != 3 || vc.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append@v2: q/k/v/cache must be 3D");
        }
        if (q.dtype != k.dtype || q.dtype != v.dtype || q.dtype != cs.dtype ||
            q.dtype != sn.dtype || q.dtype != kc.dtype || q.dtype != vc.dtype) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append@v2: float dtypes must match");
        }
        if (!k.same_shape(v) || !kc.same_shape(vc) || q.dims[0] != k.dims[0] ||
            q.dims[2] != k.dims[2] || k.dims[1] != kc.dims[1] || k.dims[2] != kc.dims[2]) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append@v2: shape mismatch");
        }
        const int64_t half_d = q.dims[2] / 2;
        if ((q.dims[2] & 1) != 0 || cs.rank != 2 || sn.rank != 2 ||
            !cs.same_shape(sn) || cs.dims[1] != half_d) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append@v2: cos/sin must be [len, D/2]");
        }
        if (pos.dtype != DType::INT32 || pos.rank != 1 || pos.dims[0] != q.dims[0]) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append@v2: pos_ids must be INT32[M]");
        }
        if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append@v2: q_out must match q");
        }
        return Status::ok();
    };
    rkva.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(c.inputs[0]);
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(rkva)); !st) return st;

    // Additive v2 op: core.rope_kv_append_i8@v2 fuses RoPE on Q/K with symmetric
    // per-token group-32 INT8 quantization (FP16 scales) straight into persistent KV cache.
    OpSchema rkv8;
    rkv8.domain = "core";
    rkv8.name = "rope_kv_append_i8";
    rkv8.since_version = 2;
    rkv8.min_inputs = 10;
    rkv8.max_inputs = 10;
    rkv8.min_outputs = 1;
    rkv8.max_outputs = 1;
    rkv8.inputs = {
        {"q", dtype_bit(DType::BF16), false, false},
        {"k", dtype_bit(DType::BF16), false, false},
        {"v", dtype_bit(DType::BF16), false, false},
        {"cos", dtype_bit(DType::BF16), false, false},
        {"sin", dtype_bit(DType::BF16), false, false},
        {"pos_ids", dtype_bit(DType::INT32), false, false},
        {"k_cache", dtype_bit(DType::INT8), false, true},
        {"v_cache", dtype_bit(DType::INT8), false, true},
        {"k_scale", dtype_bit(DType::FP16), false, true},
        {"v_scale", dtype_bit(DType::FP16), false, true},
    };
    rkv8.outputs = {{"q_out", dtype_bit(DType::BF16), false, false}};
    rkv8.attrs = {
        {"head_dim", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"interleaved", AttrKind::Bool, false, true, false},
    };
    rkv8.flags = OpFlags::HipGraphSafe; // Mutates k_cache/v_cache/k_scale/v_scale in-place.
    rkv8.verify = [](const OpCallView& c) {
        const TensorDesc& q = c.inputs[0];
        const TensorDesc& k = c.inputs[1];
        const TensorDesc& v = c.inputs[2];
        const TensorDesc& cs = c.inputs[3];
        const TensorDesc& sn = c.inputs[4];
        const TensorDesc& pos = c.inputs[5];
        const TensorDesc& kc = c.inputs[6];
        const TensorDesc& vc = c.inputs[7];
        const TensorDesc& ks = c.inputs[8];
        const TensorDesc& vs = c.inputs[9];
        if (q.rank != 3 || k.rank != 3 || v.rank != 3 || kc.rank != 3 || vc.rank != 3 || ks.rank != 3 || vs.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append_i8@v2: expected 3D tensors");
        }
        if (q.dims[2] != 128 || !k.same_shape(v) || !kc.same_shape(vc) || !ks.same_shape(vs) ||
            q.dims[0] != k.dims[0] || q.dims[2] != k.dims[2] ||
            k.dims[1] != kc.dims[1] || k.dims[2] != kc.dims[2] ||
            ks.dims[0] != kc.dims[0] || ks.dims[1] != kc.dims[1] || ks.dims[2] != 4) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append_i8@v2: shape mismatch (requires D=128, g32 scales=4)");
        }
        if (cs.rank != 2 || sn.rank != 2 || !cs.same_shape(sn) || cs.dims[1] != 64) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append_i8@v2: cos/sin must be [len, 64]");
        }
        if (pos.dtype != DType::INT32 || pos.rank != 1 || pos.dims[0] != q.dims[0]) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append_i8@v2: pos_ids must be INT32[M]");
        }
        if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append_i8@v2: q_out must match q");
        }
        return Status::ok();
    };
    rkv8.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(c.inputs[0]);
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(rkv8)); !st) return st;

    // Additive v2 op: core.sdpa_kv_i8@v2 attends BF16 Q against persistent INT8 g32_fp16 KV cache.
    OpSchema sdpa8;
    sdpa8.domain = "core";
    sdpa8.name = "sdpa_kv_i8";
    sdpa8.since_version = 2;
    sdpa8.min_inputs = 5;
    sdpa8.max_inputs = 6;
    sdpa8.min_outputs = 1;
    sdpa8.max_outputs = 1;
    sdpa8.inputs = {
        {"q", dtype_bit(DType::BF16), false, false},
        {"k_cache", dtype_bit(DType::INT8), false, false},
        {"v_cache", dtype_bit(DType::INT8), false, false},
        {"k_scale", dtype_bit(DType::FP16), false, false},
        {"v_scale", dtype_bit(DType::FP16), false, false},
        {"seq_len", dtype_bit(DType::INT32), true, false},
    };
    sdpa8.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    sdpa8.attrs = {
        {"scale", AttrKind::F64, false, true, 0.0},
        {"causal", AttrKind::Bool, false, true, true},
    };
    sdpa8.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    sdpa8.verify = [](const OpCallView& c) {
        const TensorDesc& q = c.inputs[0];
        const TensorDesc& kc = c.inputs[1];
        const TensorDesc& vc = c.inputs[2];
        const TensorDesc& ks = c.inputs[3];
        const TensorDesc& vs = c.inputs[4];
        if (q.rank != 3 || kc.rank != 3 || vc.rank != 3 || ks.rank != 3 || vs.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_i8@v2: expected 3D tensors");
        }
        if (q.dims[2] != 128 || !kc.same_shape(vc) || !ks.same_shape(vs) ||
            kc.dims[2] != 128 || ks.dims[0] != kc.dims[0] || ks.dims[1] != kc.dims[1] || ks.dims[2] != 4) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_i8@v2: cache/scale shape mismatch");
        }
        if (kc.dims[1] <= 0 || (q.dims[1] % kc.dims[1]) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_i8@v2: q heads must be divisible by kv heads");
        }
        if (c.inputs.size() == 6) {
            const TensorDesc& sl = c.inputs[5];
            if (sl.dtype != DType::INT32 || sl.rank != 1 || sl.dims[0] != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_i8@v2: seq_len must be INT32[1]");
            }
        }
        if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_i8@v2: output must match q");
        }
        return Status::ok();
    };
    sdpa8.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(c.inputs[0]);
        return Status::ok();
    };
    return registry.register_op(std::move(sdpa8));
}

} // namespace loom
