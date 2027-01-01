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
    rkva.max_inputs = 9;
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
        {"tree_depth", dtype_bit(DType::INT32), true, false},
    };
    rkva.outputs = {{"q_out", kFloatDTypes, false, false}};
    rkva.attrs = {
        {"head_dim", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"interleaved", AttrKind::Bool, false, true, false},
        {"ring", AttrKind::Bool, false, true, false},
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
        if (c.inputs.size() == 9) {
            const TensorDesc& rpos = c.inputs[8];
            if (rpos.dtype != DType::INT32 || rpos.rank != 1 || rpos.dims[0] != q.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.rope_kv_append@v2: tree_depth must be INT32[M]");
            }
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
        {"ring", AttrKind::Bool, false, true, false},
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
        {"sliding_window", AttrKind::I64, false, true, int64_t{0}},
        {"ring", AttrKind::Bool, false, true, false},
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
    if (Status st = registry.register_op(std::move(sdpa8)); !st) return st;

    // Additive v2 op: core.kv_append_i8@v2 quantizes BF16 k/v [M, HKV, 128] into persistent INT8 g32_fp16 KV.
    OpSchema kva8;
    kva8.domain = "core";
    kva8.name = "kv_append_i8";
    kva8.since_version = 2;
    kva8.min_inputs = 7;
    kva8.max_inputs = 7;
    kva8.min_outputs = 0;
    kva8.max_outputs = 0;
    kva8.inputs = {
        {"k_new", dtype_bit(DType::BF16), false, false},
        {"v_new", dtype_bit(DType::BF16), false, false},
        {"k_cache", dtype_bit(DType::INT8), false, true},
        {"v_cache", dtype_bit(DType::INT8), false, true},
        {"k_scale", dtype_bit(DType::FP16), false, true},
        {"v_scale", dtype_bit(DType::FP16), false, true},
        {"pos_ids", dtype_bit(DType::INT32), false, false},
    };
    kva8.attrs = {
        {"ring", AttrKind::Bool, false, true, false},
    };
    kva8.flags = OpFlags::HipGraphSafe; // Not Pure: mutates k_cache/v_cache/scales in-place.
    kva8.verify = [](const OpCallView& c) {
        const TensorDesc& kn = c.inputs[0];
        const TensorDesc& vn = c.inputs[1];
        const TensorDesc& kc = c.inputs[2];
        const TensorDesc& vc = c.inputs[3];
        const TensorDesc& ks = c.inputs[4];
        const TensorDesc& vs = c.inputs[5];
        const TensorDesc& pos = c.inputs[6];
        if (kn.rank != 3 || vn.rank != 3 || kc.rank != 3 || vc.rank != 3 || ks.rank != 3 || vs.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append_i8@v2: expected 3D tensors");
        }
        if (!kn.same_shape_and_dtype(vn) || !kc.same_shape(vc) || !ks.same_shape(vs) ||
            kn.dims[2] != 128 || kc.dims[2] != 128 || kc.dims[1] != kn.dims[1] ||
            ks.dims[0] != kc.dims[0] || ks.dims[1] != kc.dims[1] || ks.dims[2] != 4) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append_i8@v2: shape mismatch (requires D=128, g=32)");
        }
        if (pos.dtype != DType::INT32 || pos.rank != 1 || pos.dims[0] != kn.dims[0]) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append_i8@v2: pos_ids must be INT32[M]");
        }
        if (!c.explicit_outputs.empty()) {
            return Status::error(StatusCode::VerifyFailed, "core.kv_append_i8@v2: expects 0 outputs");
        }
        return Status::ok();
    };
    kva8.infer_outputs = [](const OpCallView&, std::vector<TensorDesc>& out) {
        out.clear();
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(kva8)); !st) return st;

    // Additive v2 op: core.linear_i4_w4a8@v2 multiplies BF16 activations against
    // offset-8 interleaved symmetric INT4 weights [N, K] with FP16 group scales [N, K/G].
    // Supports unrotated (rot_block=0) and per-linear blockwise RWHT-128 (rot_block=128),
    // group_size in {32, 128, K} (K = 4 bpw per-channel), and dynamic A8 group_size in {32, 128, 0/K}.
    OpSchema li4;
    li4.domain = "core";
    li4.name = "linear_i4_w4a8";
    li4.since_version = 2;
    li4.min_inputs = 3;
    li4.max_inputs = 3;
    li4.min_outputs = 1;
    li4.max_outputs = 1;
    li4.inputs = {
        {"x", dtype_bit(DType::BF16), false, false},
        {"weight", dtype_bit(DType::INT4_SYM_G), false, false},
        {"w_scale", dtype_bit(DType::FP16), false, false},
    };
    li4.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    li4.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
        {"trans_b", AttrKind::Bool, false, true, true},
    };
    li4.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li4.verify = [](const OpCallView& c) {
        const TensorDesc& x = c.inputs[0];
        const TensorDesc& w = c.inputs[1];
        const TensorDesc& ws = c.inputs[2];
        if (!c.attrs.get_bool("trans_b", true)) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8@v2: trans_b must be true");
        }
        if ((x.rank != 2 && x.rank != 3) || w.rank != 2 || ws.rank != 2) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8@v2: x rank 2/3, weight/w_scale rank 2 required");
        }
        const int64_t k_x = x.dims[x.rank - 1];
        const int64_t n_w = w.dims[0];
        const int64_t k_w = w.dims[1];
        if (k_x != k_w || k_w <= 0 || (k_w % 32) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8@v2: K mismatch or not multiple of 32");
        }
        const int64_t g_w = c.attrs.get_i64("group_size", 32);
        if (g_w <= 0 || (k_w % g_w) != 0 || (g_w != 32 && g_w != 128 && g_w != k_w)) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8@v2: group_size must be 32, 128, or K");
        }
        if (ws.dims[0] != n_w || ws.dims[1] != (k_w / g_w)) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8@v2: w_scale shape must be [N, K/group_size]");
        }
        const int64_t g_a = c.attrs.get_i64("act_group_size", 32);
        const int64_t eff_ga = (g_a == 0) ? k_w : g_a;
        if (eff_ga <= 0 || (k_w % eff_ga) != 0 || (eff_ga != 32 && eff_ga != 128 && eff_ga != k_w)) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8@v2: act_group_size must be 0, 32, 128, or K");
        }
        const int64_t rb = c.attrs.get_i64("rot_block", 0);
        if (rb != 0 && (rb != 128 || (k_w % 128) != 0)) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8@v2: rot_block must be 0 or 128 (dividing K)");
        }
        if (!c.explicit_outputs.empty()) {
            std::vector<int64_t> shape;
            for (uint32_t i = 0; i + 1 < x.rank; ++i) shape.push_back(x.dims[i]);
            shape.push_back(n_w);
            const TensorDesc expected = TensorDesc::make_dense_vec(DType::BF16, shape);
            if (!expected.same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8@v2: output mismatch");
            }
        }
        return Status::ok();
    };
    li4.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const TensorDesc& x = c.inputs[0];
        const TensorDesc& w = c.inputs[1];
        std::vector<int64_t> shape;
        shape.reserve(x.rank);
        for (uint32_t i = 0; i + 1 < x.rank; ++i) shape.push_back(x.dims[i]);
        shape.push_back(w.dims[0]);
        out.clear();
        out.push_back(TensorDesc::make_dense_vec(DType::BF16, shape));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li4)); !st) return st;

    // Additive v2 op: core.linear_i8_w8a8@v2 on-the-fly A8 activation quant + per-channel symmetric INT8 weights.
    // Weight layout: dense row-major int8 [N, K]; w_scale: FP16 [N] one scale per output row.
    OpSchema li8;
    li8.domain = "core";
    li8.name = "linear_i8_w8a8";
    li8.since_version = 2;
    li8.min_inputs = 3;
    li8.max_inputs = 3;
    li8.min_outputs = 1;
    li8.max_outputs = 1;
    li8.inputs = {
        {"x", dtype_bit(DType::BF16), false, false},
        {"weight", dtype_bit(DType::INT8), false, false},
        {"w_scale", dtype_bit(DType::FP16), false, false},
    };
    li8.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    li8.attrs = {
        {"trans_b", AttrKind::Bool, false, true, true},
        {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
    };
    li8.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li8.verify = [](const OpCallView& c) {
        const TensorDesc& x = c.inputs[0];
        const TensorDesc& w = c.inputs[1];
        const TensorDesc& ws = c.inputs[2];
        if (!c.attrs.get_bool("trans_b", true)) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8@v2: trans_b must be true");
        }
        const int64_t rb = c.attrs.get_i64("rot_block", 0);
        if (rb != 0 && rb != 128) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8@v2: rot_block must be 0 or 128");
        }
        if ((x.rank != 2 && x.rank != 3) || w.rank != 2 || ws.rank != 1) {
            return Status::error(StatusCode::VerifyFailed,
                                 "core.linear_i8_w8a8@v2: x rank 2/3, weight rank 2, w_scale rank 1 required");
        }
        if (w.layout != LayoutKind::DenseContiguous || ws.layout != LayoutKind::DenseContiguous) {
            return Status::error(StatusCode::VerifyFailed,
                                 "core.linear_i8_w8a8@v2: weight and w_scale must be dense contiguous");
        }
        const int64_t k_x = x.dims[x.rank - 1];
        const int64_t n_w = w.dims[0];
        const int64_t k_w = w.dims[1];
        if (k_x != k_w || k_w <= 0 || (k_w % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed,
                                 "core.linear_i8_w8a8@v2: K mismatch or not multiple of 128");
        }
        if (n_w <= 0 || ws.dims[0] != n_w) {
            return Status::error(StatusCode::VerifyFailed,
                                 "core.linear_i8_w8a8@v2: w_scale shape must be [N]");
        }
        if (!c.explicit_outputs.empty()) {
            std::vector<int64_t> shape;
            for (uint32_t i = 0; i + 1 < x.rank; ++i) shape.push_back(x.dims[i]);
            shape.push_back(n_w);
            if (!TensorDesc::make_dense_vec(DType::BF16, shape).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8@v2: output mismatch");
            }
        }
        return Status::ok();
    };
    li8.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const TensorDesc& x = c.inputs[0];
        const TensorDesc& w = c.inputs[1];
        std::vector<int64_t> shape;
        shape.reserve(x.rank);
        for (uint32_t i = 0; i + 1 < x.rank; ++i) shape.push_back(x.dims[i]);
        shape.push_back(w.dims[0]);
        out.clear();
        out.push_back(TensorDesc::make_dense_vec(DType::BF16, shape));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li8)); !st) return st;

    // Additive v2 op: core.linear_i8_w8a8_qkv@v2 fused Q+K+V INT8 W8A8 projection (quantizes x once).
    OpSchema li8_qkv;
    li8_qkv.domain = "core";
    li8_qkv.name = "linear_i8_w8a8_qkv";
    li8_qkv.since_version = 2;
    li8_qkv.min_inputs = 7;
    li8_qkv.max_inputs = 7;
    li8_qkv.min_outputs = 3;
    li8_qkv.max_outputs = 3;
    li8_qkv.inputs = {
        {"x", dtype_bit(DType::BF16), false, false},
        {"wq", dtype_bit(DType::INT8), false, false},
        {"wsq", dtype_bit(DType::FP16), false, false},
        {"wk", dtype_bit(DType::INT8), false, false},
        {"wsk", dtype_bit(DType::FP16), false, false},
        {"wv", dtype_bit(DType::INT8), false, false},
        {"wsv", dtype_bit(DType::FP16), false, false},
    };
    li8_qkv.outputs = {
        {"yq", dtype_bit(DType::BF16), false, false},
        {"yk", dtype_bit(DType::BF16), false, false},
        {"yv", dtype_bit(DType::BF16), false, false},
    };
    li8_qkv.attrs = {
        {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
    };
    li8_qkv.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li8_qkv.verify = [](const OpCallView& c) {
        const int64_t rb = c.attrs.get_i64("rot_block", 0);
        if (rb != 0 && rb != 128) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv@v2: rot_block must be 0 or 128");
        }
        const TensorDesc& x = c.inputs[0];
        if (x.rank != 2 && x.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv@v2: x rank 2/3 required");
        }
        const int64_t k_x = x.dims[x.rank - 1];
        if (k_x <= 0 || (k_x % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv@v2: K must be positive multiple of 128");
        }
        for (size_t i = 0; i < 3; ++i) {
            const TensorDesc& w = c.inputs[1 + i * 2];
            const TensorDesc& ws = c.inputs[2 + i * 2];
            if (w.rank != 2 || ws.rank != 1 || w.layout != LayoutKind::DenseContiguous || ws.layout != LayoutKind::DenseContiguous) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv@v2: dense 2D w and 1D ws required");
            }
            if (w.dims[1] != k_x || w.dims[0] <= 0 || ws.dims[0] != w.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv@v2: weight/scale shape mismatch");
            }
        }
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 3) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv@v2: 3 outputs required");
            }
            for (size_t i = 0; i < 3; ++i) {
                std::vector<int64_t> shape;
                for (uint32_t d = 0; d + 1 < x.rank; ++d) shape.push_back(x.dims[d]);
                shape.push_back(c.inputs[1 + i * 2].dims[0]);
                if (!TensorDesc::make_dense_vec(DType::BF16, shape).same_shape_and_dtype(c.explicit_outputs[i])) {
                    return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv@v2: output mismatch");
                }
            }
        }
        return Status::ok();
    };
    li8_qkv.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const TensorDesc& x = c.inputs[0];
        out.clear();
        for (size_t i = 0; i < 3; ++i) {
            std::vector<int64_t> shape;
            shape.reserve(x.rank);
            for (uint32_t d = 0; d + 1 < x.rank; ++d) shape.push_back(x.dims[d]);
            shape.push_back(c.inputs[1 + i * 2].dims[0]);
            out.push_back(TensorDesc::make_dense_vec(DType::BF16, shape));
        }
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li8_qkv)); !st) return st;

    // Additive v2 op: core.linear_i8_w8a8_qkv4@v2 fused 4-way INT8 W8A8 projections
    // sharing one input quantization (Zaya q/k/v_cur/v_delayed style).
    OpSchema li8_qkv4;
    li8_qkv4.domain = "core";
    li8_qkv4.name = "linear_i8_w8a8_qkv4";
    li8_qkv4.since_version = 2;
    li8_qkv4.min_inputs = 9;
    li8_qkv4.max_inputs = 9;
    li8_qkv4.min_outputs = 4;
    li8_qkv4.max_outputs = 4;
    li8_qkv4.inputs = {
        {"x", dtype_bit(DType::BF16), false, false},
        {"w0", dtype_bit(DType::INT8), false, false},
        {"ws0", dtype_bit(DType::FP16), false, false},
        {"w1", dtype_bit(DType::INT8), false, false},
        {"ws1", dtype_bit(DType::FP16), false, false},
        {"w2", dtype_bit(DType::INT8), false, false},
        {"ws2", dtype_bit(DType::FP16), false, false},
        {"w3", dtype_bit(DType::INT8), false, false},
        {"ws3", dtype_bit(DType::FP16), false, false},
    };
    li8_qkv4.outputs = {
        {"y0", dtype_bit(DType::BF16), false, false},
        {"y1", dtype_bit(DType::BF16), false, false},
        {"y2", dtype_bit(DType::BF16), false, false},
        {"y3", dtype_bit(DType::BF16), false, false},
    };
    li8_qkv4.attrs = {
        {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
    };
    li8_qkv4.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li8_qkv4.verify = [](const OpCallView& c) {
        const int64_t rb = c.attrs.get_i64("rot_block", 0);
        if (rb != 0 && rb != 128) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4@v2: rot_block must be 0 or 128");
        }
        const TensorDesc& x = c.inputs[0];
        if (x.rank != 2 && x.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4@v2: x rank 2/3 required");
        }
        const int64_t k_x = x.dims[x.rank - 1];
        if (k_x <= 0 || (k_x % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4@v2: K must be positive multiple of 128");
        }
        for (size_t i = 0; i < 4; ++i) {
            const TensorDesc& w = c.inputs[1 + i * 2];
            const TensorDesc& ws = c.inputs[2 + i * 2];
            if (w.rank != 2 || ws.rank != 1 || w.layout != LayoutKind::DenseContiguous || ws.layout != LayoutKind::DenseContiguous) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4@v2: dense 2D w and 1D ws required");
            }
            if (w.dims[1] != k_x || w.dims[0] <= 0 || ws.dims[0] != w.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4@v2: weight/scale shape mismatch");
            }
        }
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 4) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4@v2: 4 outputs required");
            }
            for (size_t i = 0; i < 4; ++i) {
                std::vector<int64_t> shape;
                for (uint32_t d = 0; d + 1 < x.rank; ++d) shape.push_back(x.dims[d]);
                shape.push_back(c.inputs[1 + i * 2].dims[0]);
                if (!TensorDesc::make_dense_vec(DType::BF16, shape).same_shape_and_dtype(c.explicit_outputs[i])) {
                    return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4@v2: output mismatch");
                }
            }
        }
        return Status::ok();
    };
    li8_qkv4.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const TensorDesc& x = c.inputs[0];
        out.clear();
        for (size_t i = 0; i < 4; ++i) {
            std::vector<int64_t> shape;
            shape.reserve(x.rank);
            for (uint32_t d = 0; d + 1 < x.rank; ++d) shape.push_back(x.dims[d]);
            shape.push_back(c.inputs[1 + i * 2].dims[0]);
            out.push_back(TensorDesc::make_dense_vec(DType::BF16, shape));
        }
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li8_qkv4)); !st) return st;

    // Additive v2 op: core.linear_i8_w8a8_qkv4_preq@v2 consumes pre-quantized INT8 input
    // (x_q/x_scale) for 4 sibling projections, skipping the activation quant kernel.
    OpSchema li8_qkv4_preq;
    li8_qkv4_preq.domain = "core";
    li8_qkv4_preq.name = "linear_i8_w8a8_qkv4_preq";
    li8_qkv4_preq.since_version = 2;
    li8_qkv4_preq.min_inputs = 10;
    li8_qkv4_preq.max_inputs = 10;
    li8_qkv4_preq.min_outputs = 4;
    li8_qkv4_preq.max_outputs = 4;
    li8_qkv4_preq.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"w0", dtype_bit(DType::INT8), false, false},
        {"ws0", dtype_bit(DType::FP16), false, false},
        {"w1", dtype_bit(DType::INT8), false, false},
        {"ws1", dtype_bit(DType::FP16), false, false},
        {"w2", dtype_bit(DType::INT8), false, false},
        {"ws2", dtype_bit(DType::FP16), false, false},
        {"w3", dtype_bit(DType::INT8), false, false},
        {"ws3", dtype_bit(DType::FP16), false, false},
    };
    li8_qkv4_preq.outputs = {
        {"y0", dtype_bit(DType::BF16), false, false},
        {"y1", dtype_bit(DType::BF16), false, false},
        {"y2", dtype_bit(DType::BF16), false, false},
        {"y3", dtype_bit(DType::BF16), false, false},
    };
    li8_qkv4_preq.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li8_qkv4_preq.verify = [](const OpCallView& c) {
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        if (xq.rank != 2 || xq.dtype != DType::INT32 || xs.rank != 2 || xs.dtype != DType::FP32 ||
            xs.dims[0] != xq.dims[0] || xs.dims[1] != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4_preq@v2: x_q [M,K/4] INT32 and x_scale [M,1] FP32 required");
        }
        const int64_t M = xq.dims[0];
        const int64_t K = xq.dims[1] * 4;
        if (M <= 0 || K <= 0 || (K % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4_preq@v2: invalid K");
        }
        for (size_t i = 0; i < 4; ++i) {
            const TensorDesc& w = c.inputs[2 + i * 2];
            const TensorDesc& ws = c.inputs[3 + i * 2];
            if (w.rank != 2 || ws.rank != 1 || w.dtype != DType::INT8 || ws.dtype != DType::FP16 ||
                w.layout != LayoutKind::DenseContiguous || ws.layout != LayoutKind::DenseContiguous) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4_preq@v2: dense INT8 w and FP16 ws required");
            }
            if (w.dims[1] != K || w.dims[0] <= 0 || ws.dims[0] != w.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4_preq@v2: weight/scale shape mismatch");
            }
        }
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 4) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4_preq@v2: 4 outputs required");
            }
            for (size_t i = 0; i < 4; ++i) {
                if (!TensorDesc::make_dense(DType::BF16, {M, c.inputs[2 + i * 2].dims[0]}).same_shape_and_dtype(c.explicit_outputs[i])) {
                    return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv4_preq@v2: output mismatch");
                }
            }
        }
        return Status::ok();
    };
    li8_qkv4_preq.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const int64_t M = c.inputs[0].dims[0];
        out.clear();
        for (size_t i = 0; i < 4; ++i) {
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[2 + i * 2].dims[0]}));
        }
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li8_qkv4_preq)); !st) return st;

    // Standalone per-token RWHT+INT8 activation quantizer matching linear_i8_w8a8_preq@v2.
    {
        OpSchema aq;
        aq.domain = "core";
        aq.name = "act_rwht_quant_a8_pt";
        aq.since_version = 2;
        aq.min_inputs = 1;
        aq.max_inputs = 1;
        aq.min_outputs = 2;
        aq.max_outputs = 2;
        aq.inputs = {{"x", dtype_bit(DType::BF16), false, false}};
        aq.outputs = {
            {"x_q", dtype_bit(DType::INT32), false, false},
            {"x_scale", dtype_bit(DType::FP32), false, false},
        };
        aq.attrs = {
            {"rot_block", AttrKind::I64, false, true, int64_t{0}},
            {"rot_seed", AttrKind::I64, false, true, int64_t{1337}},
        };
        aq.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        aq.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            if (x.rank != 2 || x.dtype != DType::BF16 || x.layout != LayoutKind::DenseContiguous ||
                x.dims[0] <= 0 || x.dims[1] <= 0 || (x.dims[1] % 128) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.act_rwht_quant_a8_pt@v2: x [M, K] BF16 with K % 128 == 0 required");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 0);
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.act_rwht_quant_a8_pt@v2: rot_block must be 0 or 128");
            }
            return Status::ok();
        };
        aq.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            const int64_t M = c.inputs[0].dims[0];
            const int64_t K = c.inputs[0].dims[1];
            out.push_back(TensorDesc::make_dense(DType::INT32, {M, K / 4}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {M, 1}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(aq)); !st) return st;
    }

    // Additive v2 ops: pre-quantized INT8 W8A8 linears consuming (x_q [M,K/4] INT32, x_scale [M,1] FP32).
    OpSchema li8_preq;
    li8_preq.domain = "core";
    li8_preq.name = "linear_i8_w8a8_preq";
    li8_preq.since_version = 2;
    li8_preq.min_inputs = 4;
    li8_preq.max_inputs = 4;
    li8_preq.min_outputs = 1;
    li8_preq.max_outputs = 1;
    li8_preq.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"w", dtype_bit(DType::INT8), false, false},
        {"ws", dtype_bit(DType::FP16), false, false},
    };
    li8_preq.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    li8_preq.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li8_preq.verify = [](const OpCallView& c) {
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        const TensorDesc& w = c.inputs[2];
        const TensorDesc& ws = c.inputs[3];
        if (xq.rank != 2 || xq.dtype != DType::INT32 || xs.rank != 2 || xs.dtype != DType::FP32 ||
            xs.dims[0] != xq.dims[0] || xs.dims[1] != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_preq@v2: x_q [M,K/4] INT32 and x_scale [M,1] FP32 required");
        }
        const int64_t M = xq.dims[0];
        const int64_t K = xq.dims[1] * 4;
        if (M <= 0 || K <= 0 || (K % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_preq@v2: invalid M/K");
        }
        if (w.rank != 2 || ws.rank != 1 || w.dtype != DType::INT8 || ws.dtype != DType::FP16 ||
            w.layout != LayoutKind::DenseContiguous || ws.layout != LayoutKind::DenseContiguous ||
            w.dims[1] != K || w.dims[0] <= 0 || ws.dims[0] != w.dims[0]) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_preq@v2: weight/scale mismatch");
        }
        if (!c.explicit_outputs.empty() &&
            (c.explicit_outputs.size() != 1 ||
             !TensorDesc::make_dense(DType::BF16, {M, w.dims[0]}).same_shape_and_dtype(c.explicit_outputs[0]))) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_preq@v2: output mismatch");
        }
        return Status::ok();
    };
    li8_preq.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[2].dims[0]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li8_preq)); !st) return st;

    OpSchema li8_qkv_preq;
    li8_qkv_preq.domain = "core";
    li8_qkv_preq.name = "linear_i8_w8a8_qkv_preq";
    li8_qkv_preq.since_version = 2;
    li8_qkv_preq.min_inputs = 8;
    li8_qkv_preq.max_inputs = 8;
    li8_qkv_preq.min_outputs = 3;
    li8_qkv_preq.max_outputs = 3;
    li8_qkv_preq.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"wq", dtype_bit(DType::INT8), false, false},
        {"wsq", dtype_bit(DType::FP16), false, false},
        {"wk", dtype_bit(DType::INT8), false, false},
        {"wsk", dtype_bit(DType::FP16), false, false},
        {"wv", dtype_bit(DType::INT8), false, false},
        {"wsv", dtype_bit(DType::FP16), false, false},
    };
    li8_qkv_preq.outputs = {
        {"yq", dtype_bit(DType::BF16), false, false},
        {"yk", dtype_bit(DType::BF16), false, false},
        {"yv", dtype_bit(DType::BF16), false, false},
    };
    li8_qkv_preq.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li8_qkv_preq.verify = [](const OpCallView& c) {
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        if (xq.rank != 2 || xq.dtype != DType::INT32 || xs.rank != 2 || xs.dtype != DType::FP32 ||
            xs.dims[0] != xq.dims[0] || xs.dims[1] != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv_preq@v2: x_q [M,K/4] INT32 and x_scale [M,1] FP32 required");
        }
        const int64_t M = xq.dims[0];
        const int64_t K = xq.dims[1] * 4;
        if (M <= 0 || K <= 0 || (K % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv_preq@v2: invalid M/K");
        }
        for (size_t i = 0; i < 3; ++i) {
            const TensorDesc& w = c.inputs[2 + i * 2];
            const TensorDesc& ws = c.inputs[3 + i * 2];
            if (w.rank != 2 || ws.rank != 1 || w.dtype != DType::INT8 || ws.dtype != DType::FP16 ||
                w.layout != LayoutKind::DenseContiguous || ws.layout != LayoutKind::DenseContiguous ||
                w.dims[1] != K || w.dims[0] <= 0 || ws.dims[0] != w.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv_preq@v2: weight/scale mismatch");
            }
        }
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 3) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv_preq@v2: 3 outputs required");
            }
            for (size_t i = 0; i < 3; ++i) {
                if (!TensorDesc::make_dense(DType::BF16, {M, c.inputs[2 + i * 2].dims[0]}).same_shape_and_dtype(c.explicit_outputs[i])) {
                    return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_qkv_preq@v2: output mismatch");
                }
            }
        }
        return Status::ok();
    };
    li8_qkv_preq.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const int64_t M = c.inputs[0].dims[0];
        out.clear();
        for (size_t i = 0; i < 3; ++i) {
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[2 + i * 2].dims[0]}));
        }
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li8_qkv_preq)); !st) return st;

    OpSchema li8_gu_preq;
    li8_gu_preq.domain = "core";
    li8_gu_preq.name = "linear_i8_w8a8_gu_silu_preq";
    li8_gu_preq.since_version = 2;
    li8_gu_preq.min_inputs = 6;
    li8_gu_preq.max_inputs = 6;
    li8_gu_preq.min_outputs = 1;
    li8_gu_preq.max_outputs = 1;
    li8_gu_preq.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"wg", dtype_bit(DType::INT8), false, false},
        {"wsg", dtype_bit(DType::FP16), false, false},
        {"wu", dtype_bit(DType::INT8), false, false},
        {"wsu", dtype_bit(DType::FP16), false, false},
    };
    li8_gu_preq.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    li8_gu_preq.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li8_gu_preq.verify = [](const OpCallView& c) {
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        if (xq.rank != 2 || xq.dtype != DType::INT32 || xs.rank != 2 || xs.dtype != DType::FP32 ||
            xs.dims[0] != xq.dims[0] || xs.dims[1] != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu_preq@v2: x_q [M,K/4] INT32 and x_scale [M,1] FP32 required");
        }
        const int64_t M = xq.dims[0];
        const int64_t K = xq.dims[1] * 4;
        if (M <= 0 || K <= 0 || (K % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu_preq@v2: invalid M/K");
        }
        for (size_t i = 0; i < 2; ++i) {
            const TensorDesc& w = c.inputs[2 + i * 2];
            const TensorDesc& ws = c.inputs[3 + i * 2];
            if (w.rank != 2 || ws.rank != 1 || w.dtype != DType::INT8 || ws.dtype != DType::FP16 ||
                w.layout != LayoutKind::DenseContiguous || ws.layout != LayoutKind::DenseContiguous ||
                w.dims[1] != K || w.dims[0] <= 0 || ws.dims[0] != w.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu_preq@v2: weight/scale mismatch");
            }
        }
        if (c.inputs[2].dims[0] != c.inputs[4].dims[0]) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu_preq@v2: gate/up N mismatch");
        }
        if (!c.explicit_outputs.empty() &&
            (c.explicit_outputs.size() != 1 ||
             !TensorDesc::make_dense(DType::BF16, {M, c.inputs[2].dims[0]}).same_shape_and_dtype(c.explicit_outputs[0]))) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu_preq@v2: output mismatch");
        }
        return Status::ok();
    };
    li8_gu_preq.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[2].dims[0]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li8_gu_preq)); !st) return st;

    // Additive v2 op: core.linear_i8_w8a8_gu_silu@v2 fused Gate+Up+SiLU*Mul INT8 W8A8 projection (quantizes x once).
    OpSchema li8_gu;
    li8_gu.domain = "core";
    li8_gu.name = "linear_i8_w8a8_gu_silu";
    li8_gu.since_version = 2;
    li8_gu.min_inputs = 5;
    li8_gu.max_inputs = 5;
    li8_gu.min_outputs = 1;
    li8_gu.max_outputs = 1;
    li8_gu.inputs = {
        {"x", dtype_bit(DType::BF16), false, false},
        {"wg", dtype_bit(DType::INT8), false, false},
        {"wsg", dtype_bit(DType::FP16), false, false},
        {"wu", dtype_bit(DType::INT8), false, false},
        {"wsu", dtype_bit(DType::FP16), false, false},
    };
    li8_gu.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    li8_gu.attrs = {
        {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
    };
    li8_gu.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    li8_gu.verify = [](const OpCallView& c) {
        const int64_t rb = c.attrs.get_i64("rot_block", 0);
        if (rb != 0 && rb != 128) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu@v2: rot_block must be 0 or 128");
        }
        const TensorDesc& x = c.inputs[0];
        if (x.rank != 2 && x.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu@v2: x rank 2/3 required");
        }
        const int64_t k_x = x.dims[x.rank - 1];
        if (k_x <= 0 || (k_x % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu@v2: K must be positive multiple of 128");
        }
        for (size_t i = 0; i < 2; ++i) {
            const TensorDesc& w = c.inputs[1 + i * 2];
            const TensorDesc& ws = c.inputs[2 + i * 2];
            if (w.rank != 2 || ws.rank != 1 || w.layout != LayoutKind::DenseContiguous || ws.layout != LayoutKind::DenseContiguous) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu@v2: dense 2D w and 1D ws required");
            }
            if (w.dims[1] != k_x || w.dims[0] <= 0 || ws.dims[0] != w.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu@v2: weight/scale shape mismatch");
            }
        }
        if (c.inputs[1].dims[0] != c.inputs[3].dims[0]) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu@v2: gate/up N mismatch");
        }
        if (!c.explicit_outputs.empty()) {
            std::vector<int64_t> shape;
            for (uint32_t d = 0; d + 1 < x.rank; ++d) shape.push_back(x.dims[d]);
            shape.push_back(c.inputs[1].dims[0]);
            if (!TensorDesc::make_dense_vec(DType::BF16, shape).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i8_w8a8_gu_silu@v2: output mismatch");
            }
        }
        return Status::ok();
    };
    li8_gu.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const TensorDesc& x = c.inputs[0];
        std::vector<int64_t> shape;
        shape.reserve(x.rank);
        for (uint32_t d = 0; d + 1 < x.rank; ++d) shape.push_back(x.dims[d]);
        shape.push_back(c.inputs[1].dims[0]);
        out.clear();
        out.push_back(TensorDesc::make_dense_vec(DType::BF16, shape));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(li8_gu)); !st) return st;

    // Additive v2 op: core.markov_i8_w8a8_chain@v2 runs all B sequential vanilla Markov draft steps
    // (W1 lookup -> per-token A8 quant -> W2 dot -> BF16 base_logits add -> argmax) on GPU without D2H syncs.
    OpSchema mk_i8;
    mk_i8.domain = "core";
    mk_i8.name = "markov_i8_w8a8_chain";
    mk_i8.since_version = 2;
    mk_i8.min_inputs = 5;
    mk_i8.max_inputs = 5;
    mk_i8.min_outputs = 1;
    mk_i8.max_outputs = 1;
    mk_i8.inputs = {
        {"prev_id", dtype_bit(DType::INT32), false, false},
        {"base_logits", dtype_bit(DType::BF16), false, false},
        {"w1", dtype_bit(DType::BF16), false, false},
        {"w2", dtype_bit(DType::INT8), false, false},
        {"ws2", dtype_bit(DType::FP16), false, false},
    };
    mk_i8.outputs = {{"draft_tokens", dtype_bit(DType::INT32), false, false}};
    mk_i8.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mk_i8.verify = [](const OpCallView& c) {
        const TensorDesc& prev = c.inputs[0];
        const TensorDesc& base = c.inputs[1];
        const TensorDesc& w1 = c.inputs[2];
        const TensorDesc& w2 = c.inputs[3];
        const TensorDesc& ws2 = c.inputs[4];
        if (prev.rank != 1 || prev.dims[0] != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.markov_i8_w8a8_chain@v2: prev_id must be [1]");
        }
        if (base.rank != 2 || base.dims[0] <= 0 || base.dims[1] <= 0) {
            return Status::error(StatusCode::VerifyFailed, "core.markov_i8_w8a8_chain@v2: base_logits must be [B, V]");
        }
        const int64_t B = base.dims[0];
        const int64_t V = base.dims[1];
        if (w1.rank != 2 || w2.rank != 2 || ws2.rank != 1 ||
            w1.dims[0] != V || w1.dims[1] != 256 ||
            w2.dims[0] != V || w2.dims[1] != 256 || ws2.dims[0] != V) {
            return Status::error(StatusCode::VerifyFailed, "core.markov_i8_w8a8_chain@v2: w1/w2 [V,256] and ws2 [V] required");
        }
        if (w1.layout != LayoutKind::DenseContiguous || w2.layout != LayoutKind::DenseContiguous ||
            ws2.layout != LayoutKind::DenseContiguous || base.layout != LayoutKind::DenseContiguous) {
            return Status::error(StatusCode::VerifyFailed, "core.markov_i8_w8a8_chain@v2: dense contiguous tensors required");
        }
        if (!c.explicit_outputs.empty() &&
            !TensorDesc::make_dense(DType::INT32, {B}).same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.markov_i8_w8a8_chain@v2: output must be INT32 [B]");
        }
        return Status::ok();
    };
    mk_i8.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::INT32, {c.inputs[1].dims[0]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mk_i8)); !st) return st;

    auto validate_q_attrs = [](int64_t k_dim, const AttrMap& attrs, int64_t& w_g, int64_t& eff_ag, int64_t& sum_g, int64_t& rb, bool require_k128, const char* op_tag) -> Status {
        if (k_dim <= 0 || (k_dim % 32) != 0) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": K must be positive multiple of 32");
        }
        w_g = attrs.get_i64("group_size", 32);
        if (w_g <= 0 || (k_dim % w_g) != 0 || (w_g != 32 && w_g != 128 && w_g != k_dim)) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": group_size must be 32, 128, or K");
        }
        const int64_t raw_ag = attrs.get_i64("act_group_size", 32);
        eff_ag = (raw_ag <= 0) ? k_dim : raw_ag;
        if (eff_ag <= 0 || (k_dim % eff_ag) != 0 || (eff_ag != 32 && eff_ag != 128 && eff_ag != k_dim)) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": act_group_size must be 0, 32, 128, or K");
        }
        rb = attrs.get_i64("rot_block", 0);
        if (rb != 0 && (rb != 128 || (k_dim % 128) != 0)) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": rot_block must be 0 or 128 (dividing K)");
        }
        if ((require_k128 || rb == 128 || eff_ag == 32 || eff_ag == 128) && (k_dim % 128) != 0) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": K must be multiple of 128");
        }
        sum_g = (w_g < eff_ag) ? w_g : eff_ag;
        return Status::ok();
    };

    auto verify_q_outputs = [](const OpCallView& c, int64_t m_dim, int64_t k_dim, int64_t eff_ag, int64_t sum_g, const char* op_tag) -> Status {
        if (c.explicit_outputs.empty()) return Status::ok();
        if (c.explicit_outputs.size() != 3) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": expects 3 outputs (x_q, x_scale, x_sum)");
        }
        if (!TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / 4}).same_shape_and_dtype(c.explicit_outputs[0]) ||
            !TensorDesc::make_dense(DType::FP32, {m_dim, k_dim / eff_ag}).same_shape_and_dtype(c.explicit_outputs[1]) ||
            !TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / sum_g}).same_shape_and_dtype(c.explicit_outputs[2])) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": output shape/dtype mismatch");
        }
        return Status::ok();
    };

    // Additive v2 op: core.act_rwht_quant_a8@v2 online optional RWHT-128 + dynamic INT8 quantization.
    OpSchema aq8;
    aq8.domain = "core";
    aq8.name = "act_rwht_quant_a8";
    aq8.since_version = 2;
    aq8.min_inputs = 1;
    aq8.max_inputs = 1;
    aq8.min_outputs = 3;
    aq8.max_outputs = 3;
    aq8.inputs = {{"x", dtype_bit(DType::BF16), false, false}};
    aq8.outputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
    };
    aq8.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
    };
    aq8.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    aq8.verify = [validate_q_attrs, verify_q_outputs](const OpCallView& c) {
        const TensorDesc& x = c.inputs[0];
        if (x.rank != 2 && x.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, "core.act_rwht_quant_a8@v2: x rank 2/3 required");
        }
        const int64_t k_dim = x.dims[x.rank - 1];
        size_t numel = 0;
        if (Status st = x.numel(numel); !st) return st;
        int64_t w_g = 0, eff_ag = 0, sum_g = 0, rb = 0;
        if (Status st = validate_q_attrs(k_dim, c.attrs, w_g, eff_ag, sum_g, rb, false, "core.act_rwht_quant_a8@v2"); !st) return st;
        const int64_t m_dim = static_cast<int64_t>(numel / static_cast<size_t>(k_dim));
        return verify_q_outputs(c, m_dim, k_dim, eff_ag, sum_g, "core.act_rwht_quant_a8@v2");
    };
    aq8.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const TensorDesc& x = c.inputs[0];
        const int64_t k_dim = x.dims[x.rank - 1];
        size_t numel = 0;
        (void)x.numel(numel);
        const int64_t m_dim = static_cast<int64_t>(numel / static_cast<size_t>(k_dim));
        const int64_t w_g = c.attrs.get_i64("group_size", 32);
        const int64_t raw_ag = c.attrs.get_i64("act_group_size", 32);
        const int64_t eff_ag = (raw_ag <= 0) ? k_dim : raw_ag;
        const int64_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / 4}));
        out.push_back(TensorDesc::make_dense(DType::FP32, {m_dim, k_dim / eff_ag}));
        out.push_back(TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / sum_g}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(aq8)); !st) return st;

    // Additive v2 op: core.rmsnorm_rwht_quant_a8@v2 fuses RMSNorm + optional RWHT-128 + A8 quant.
    OpSchema rq8;
    rq8.domain = "core";
    rq8.name = "rmsnorm_rwht_quant_a8";
    rq8.since_version = 2;
    rq8.min_inputs = 2;
    rq8.max_inputs = 2;
    rq8.min_outputs = 3;
    rq8.max_outputs = 3;
    rq8.inputs = {
        {"x", dtype_bit(DType::BF16), false, false},
        {"w_norm", dtype_bit(DType::BF16), false, false},
    };
    rq8.outputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
    };
    rq8.attrs = {
        {"eps", AttrKind::F64, false, true, 1e-6},
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
        {"bf16_round", AttrKind::Bool, false, true, false},
    };
    rq8.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    rq8.verify = [validate_q_attrs, verify_q_outputs](const OpCallView& c) {
        const TensorDesc& x = c.inputs[0];
        const TensorDesc& wn = c.inputs[1];
        if ((x.rank != 2 && x.rank != 3) || wn.rank != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_rwht_quant_a8@v2: x rank 2/3, w_norm rank 1 required");
        }
        const int64_t k_dim = x.dims[x.rank - 1];
        if (wn.dims[0] != k_dim) {
            return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_rwht_quant_a8@v2: w_norm length mismatch");
        }
        size_t numel = 0;
        if (Status st = x.numel(numel); !st) return st;
        int64_t w_g = 0, eff_ag = 0, sum_g = 0, rb = 0;
        if (Status st = validate_q_attrs(k_dim, c.attrs, w_g, eff_ag, sum_g, rb, true, "core.rmsnorm_rwht_quant_a8@v2"); !st) return st;
        const int64_t m_dim = static_cast<int64_t>(numel / static_cast<size_t>(k_dim));
        return verify_q_outputs(c, m_dim, k_dim, eff_ag, sum_g, "core.rmsnorm_rwht_quant_a8@v2");
    };
    rq8.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const TensorDesc& x = c.inputs[0];
        const int64_t k_dim = x.dims[x.rank - 1];
        size_t numel = 0;
        (void)x.numel(numel);
        const int64_t m_dim = static_cast<int64_t>(numel / static_cast<size_t>(k_dim));
        const int64_t w_g = c.attrs.get_i64("group_size", 32);
        const int64_t raw_ag = c.attrs.get_i64("act_group_size", 32);
        const int64_t eff_ag = (raw_ag <= 0) ? k_dim : raw_ag;
        const int64_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / 4}));
        out.push_back(TensorDesc::make_dense(DType::FP32, {m_dim, k_dim / eff_ag}));
        out.push_back(TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / sum_g}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(rq8)); !st) return st;

    // Additive v2 op: core.rmsnorm_quant_out@v2 fuses RMSNorm (BF16 output) + optional
    // RWHT-128 + A8 quant so the mixed-expert gate path does not need a separate quant pass.
    {
        OpSchema s;
        s.domain = "core"; s.name = "rmsnorm_quant_out"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 4; s.max_outputs = 4;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w_norm", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {
            {"y", dtype_bit(DType::BF16), false, false},
            {"x_q", dtype_bit(DType::INT32), false, false},
            {"x_scale", dtype_bit(DType::FP32), false, false},
            {"x_sum", dtype_bit(DType::INT32), false, false},
        };
        s.attrs = {
            {"eps", AttrKind::F64, false, true, 1e-6},
            {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
            {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
            {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
            {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [validate_q_attrs](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& wn = c.inputs[1];
            if (x.rank != 2 || wn.rank != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_quant_out@v2: x rank 2 and w_norm rank 1 required");
            }
            const int64_t m = x.dims[0], k = x.dims[1];
            if (wn.dims[0] != k) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_quant_out@v2: w_norm length mismatch");
            }
            int64_t w_g = 0, eff_ag = 0, sum_g = 0, rb = 0;
            if (Status st = validate_q_attrs(k, c.attrs, w_g, eff_ag, sum_g, rb, true, "core.rmsnorm_quant_out@v2"); !st) return st;
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 4 ||
                    !TensorDesc::make_dense(DType::BF16, {m, k}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::INT32, {m, k / 4}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::FP32, {m, k / eff_ag}).same_shape_and_dtype(c.explicit_outputs[2]) ||
                    !TensorDesc::make_dense(DType::INT32, {m, k / sum_g}).same_shape_and_dtype(c.explicit_outputs[3])) {
                    return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_quant_out@v2: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& x = c.inputs[0];
            const int64_t m = x.dims[0], k = x.dims[1];
            const int64_t w_g = c.attrs.get_i64("group_size", 32);
            const int64_t raw_ag = c.attrs.get_i64("act_group_size", 32);
            const int64_t eff_ag = (raw_ag <= 0) ? k : raw_ag;
            const int64_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {m, k}));
            out.push_back(TensorDesc::make_dense(DType::INT32, {m, k / 4}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {m, k / eff_ag}));
            out.push_back(TensorDesc::make_dense(DType::INT32, {m, k / sum_g}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    // Additive v2 op: core.silu_mul_quant_out@v2 fuses silu(gate)*up (BF16 output) +
    // optional RWHT-128 + A8 quant for the mixed-expert down projection.
    {
        OpSchema s;
        s.domain = "core"; s.name = "silu_mul_quant_out"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 4; s.max_outputs = 4;
        s.inputs = {
            {"g", dtype_bit(DType::BF16), false, false},
            {"u", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {
            {"y", dtype_bit(DType::BF16), false, false},
            {"x_q", dtype_bit(DType::INT32), false, false},
            {"x_scale", dtype_bit(DType::FP32), false, false},
            {"x_sum", dtype_bit(DType::INT32), false, false},
        };
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
            {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
            {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
            {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [validate_q_attrs](const OpCallView& c) {
            const TensorDesc& g = c.inputs[0];
            const TensorDesc& u = c.inputs[1];
            if ((g.rank != 2 && g.rank != 3) || !g.same_shape(u)) {
                return Status::error(StatusCode::VerifyFailed, "core.silu_mul_quant_out@v2: g/u must have identical rank 2/3 shapes");
            }
            const int64_t k = g.dims[g.rank - 1];
            size_t numel = 0;
            if (Status st = g.numel(numel); !st) return st;
            const int64_t rows = static_cast<int64_t>(numel / static_cast<size_t>(k));
            int64_t w_g = 0, eff_ag = 0, sum_g = 0, rb = 0;
            if (Status st = validate_q_attrs(k, c.attrs, w_g, eff_ag, sum_g, rb, true, "core.silu_mul_quant_out@v2"); !st) return st;
            if (!c.explicit_outputs.empty()) {
                std::vector<int64_t> yshape;
                for (uint32_t di = 0; di < g.rank; ++di) yshape.push_back(g.dims[di]);
                if (c.explicit_outputs.size() != 4 ||
                    !TensorDesc::make_dense_vec(DType::BF16, yshape).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::INT32, {rows, k / 4}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::FP32, {rows, k / eff_ag}).same_shape_and_dtype(c.explicit_outputs[2]) ||
                    !TensorDesc::make_dense(DType::INT32, {rows, k / sum_g}).same_shape_and_dtype(c.explicit_outputs[3])) {
                    return Status::error(StatusCode::VerifyFailed, "core.silu_mul_quant_out@v2: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& g = c.inputs[0];
            const int64_t k = g.dims[g.rank - 1];
            size_t numel = 0;
            (void)g.numel(numel);
            const int64_t rows = static_cast<int64_t>(numel / static_cast<size_t>(k));
            const int64_t w_g = c.attrs.get_i64("group_size", 32);
            const int64_t raw_ag = c.attrs.get_i64("act_group_size", 32);
            const int64_t eff_ag = (raw_ag <= 0) ? k : raw_ag;
            const int64_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
            std::vector<int64_t> yshape;
            for (uint32_t di = 0; di < g.rank; ++di) yshape.push_back(g.dims[di]);
            out.clear();
            out.push_back(TensorDesc::make_dense_vec(DType::BF16, yshape));
            out.push_back(TensorDesc::make_dense(DType::INT32, {rows, k / 4}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {rows, k / eff_ag}));
            out.push_back(TensorDesc::make_dense(DType::INT32, {rows, k / sum_g}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    auto verify_preq_inputs = [](const TensorDesc& xq, const TensorDesc& xs, const TensorDesc& xsum,
                                 const TensorDesc& w, const TensorDesc& ws, const AttrMap& attrs,
                                 int64_t& m_dim, int64_t& k_dim, int64_t& w_g, int64_t& eff_ag, int64_t& sum_g,
                                 const char* op_tag) -> Status {
        if (xq.rank != 2 || xs.rank != 2 || xsum.rank != 2 || w.rank != 2 || ws.rank != 2) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": all inputs must be rank 2");
        }
        m_dim = xq.dims[0];
        k_dim = w.dims[1];
        if (k_dim <= 0 || (k_dim % 32) != 0 || xq.dims[1] != k_dim / 4) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": x_q shape mismatch");
        }
        w_g = attrs.get_i64("group_size", 32);
        const int64_t raw_ag = attrs.get_i64("act_group_size", 32);
        eff_ag = (raw_ag <= 0) ? k_dim : raw_ag;
        if (w_g <= 0 || (k_dim % w_g) != 0 || (w_g != 32 && w_g != 128 && w_g != k_dim) ||
            eff_ag <= 0 || (k_dim % eff_ag) != 0 || (eff_ag != 32 && eff_ag != 128 && eff_ag != k_dim)) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": invalid group_size/act_group_size");
        }
        sum_g = (w_g < eff_ag) ? w_g : eff_ag;
        if (xs.dims[0] != m_dim || xs.dims[1] != k_dim / eff_ag ||
            xsum.dims[0] != m_dim || xsum.dims[1] != k_dim / sum_g ||
            ws.dims[0] != w.dims[0] || ws.dims[1] != k_dim / w_g) {
            return Status::error(StatusCode::VerifyFailed, std::string(op_tag) + ": scale/sum shape mismatch");
        }
        return Status::ok();
    };

    // Additive v2 op: core.linear_i4_w4a8_preq@v2 consumes pre-quantized (x_q, x_scale, x_sum).
    OpSchema preq;
    preq.domain = "core";
    preq.name = "linear_i4_w4a8_preq";
    preq.since_version = 2;
    preq.min_inputs = 5;
    preq.max_inputs = 5;
    preq.min_outputs = 1;
    preq.max_outputs = 1;
    preq.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
        {"weight", dtype_bit(DType::INT4_SYM_G), false, false},
        {"w_scale", dtype_bit(DType::FP16), false, false},
    };
    preq.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    preq.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"trans_b", AttrKind::Bool, false, true, true},
    };
    preq.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    preq.verify = [verify_preq_inputs](const OpCallView& c) {
        if (!c.attrs.get_bool("trans_b", true)) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_preq@v2: trans_b must be true");
        }
        int64_t m = 0, k = 0, wg = 0, ag = 0, sg = 0;
        if (Status st = verify_preq_inputs(c.inputs[0], c.inputs[1], c.inputs[2], c.inputs[3], c.inputs[4], c.attrs, m, k, wg, ag, sg, "core.linear_i4_w4a8_preq@v2"); !st) return st;
        if (!c.explicit_outputs.empty() &&
            !TensorDesc::make_dense(DType::BF16, {m, c.inputs[3].dims[0]}).same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_preq@v2: output mismatch");
        }
        return Status::ok();
    };
    preq.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[3].dims[0]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(preq)); !st) return st;

    // Additive v2 op: core.linear_i4_w4a8_qkv@v2 zero-repack fused M=1 Q+K+V GEMV.
    OpSchema qkv;
    qkv.domain = "core";
    qkv.name = "linear_i4_w4a8_qkv";
    qkv.since_version = 2;
    qkv.min_inputs = 9;
    qkv.max_inputs = 9;
    qkv.min_outputs = 3;
    qkv.max_outputs = 3;
    qkv.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
        {"wq", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsq", dtype_bit(DType::FP16), false, false},
        {"wk", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsk", dtype_bit(DType::FP16), false, false},
        {"wv", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsv", dtype_bit(DType::FP16), false, false},
    };
    qkv.outputs = {
        {"q", dtype_bit(DType::BF16), false, false},
        {"k", dtype_bit(DType::BF16), false, false},
        {"v", dtype_bit(DType::BF16), false, false},
    };
    qkv.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
    };
    qkv.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    qkv.verify = [verify_preq_inputs](const OpCallView& c) {
        int64_t m = 0, k = 0, wg = 0, ag = 0, sg = 0;
        if (Status st = verify_preq_inputs(c.inputs[0], c.inputs[1], c.inputs[2], c.inputs[3], c.inputs[4], c.attrs, m, k, wg, ag, sg, "core.linear_i4_w4a8_qkv@v2"); !st) return st;
        if (m != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_qkv@v2: requires M=1");
        }
        if (Status st = verify_preq_inputs(c.inputs[0], c.inputs[1], c.inputs[2], c.inputs[5], c.inputs[6], c.attrs, m, k, wg, ag, sg, "core.linear_i4_w4a8_qkv@v2"); !st) return st;
        if (Status st = verify_preq_inputs(c.inputs[0], c.inputs[1], c.inputs[2], c.inputs[7], c.inputs[8], c.attrs, m, k, wg, ag, sg, "core.linear_i4_w4a8_qkv@v2"); !st) return st;
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 3 ||
                !TensorDesc::make_dense(DType::BF16, {1, c.inputs[3].dims[0]}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                !TensorDesc::make_dense(DType::BF16, {1, c.inputs[5].dims[0]}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                !TensorDesc::make_dense(DType::BF16, {1, c.inputs[7].dims[0]}).same_shape_and_dtype(c.explicit_outputs[2])) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_qkv@v2: output mismatch");
            }
        }
        return Status::ok();
    };
    qkv.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {1, c.inputs[3].dims[0]}));
        out.push_back(TensorDesc::make_dense(DType::BF16, {1, c.inputs[5].dims[0]}));
        out.push_back(TensorDesc::make_dense(DType::BF16, {1, c.inputs[7].dims[0]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(qkv)); !st) return st;

    // Additive v2 op: core.linear_i4_w4a8_gu_silu@v2 zero-repack fused M=1 Gate+Up+SiLU*Mul GEMV.
    OpSchema gu;
    gu.domain = "core";
    gu.name = "linear_i4_w4a8_gu_silu";
    gu.since_version = 2;
    gu.min_inputs = 7;
    gu.max_inputs = 7;
    gu.min_outputs = 1;
    gu.max_outputs = 1;
    gu.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
        {"wg", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsg", dtype_bit(DType::FP16), false, false},
        {"wu", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsu", dtype_bit(DType::FP16), false, false},
    };
    gu.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    gu.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
    };
    gu.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    gu.verify = [verify_preq_inputs](const OpCallView& c) {
        int64_t m = 0, k = 0, wg = 0, ag = 0, sg = 0;
        if (Status st = verify_preq_inputs(c.inputs[0], c.inputs[1], c.inputs[2], c.inputs[3], c.inputs[4], c.attrs, m, k, wg, ag, sg, "core.linear_i4_w4a8_gu_silu@v2"); !st) return st;
        if (m != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_gu_silu@v2: requires M=1");
        }
        if (Status st = verify_preq_inputs(c.inputs[0], c.inputs[1], c.inputs[2], c.inputs[5], c.inputs[6], c.attrs, m, k, wg, ag, sg, "core.linear_i4_w4a8_gu_silu@v2"); !st) return st;
        if (c.inputs[3].dims[0] != c.inputs[5].dims[0]) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_gu_silu@v2: gate/up N mismatch");
        }
        if (!c.explicit_outputs.empty() &&
            !TensorDesc::make_dense(DType::BF16, {1, c.inputs[3].dims[0]}).same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_gu_silu@v2: output mismatch");
        }
        return Status::ok();
    };
    gu.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {1, c.inputs[3].dims[0]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(gu)); !st) return st;

    // Additive v2 op: core.add_rmsnorm_rwht_quant_a8@v2 fuses residual add + RMSNorm + RWHT-128 + A8 quant.
    OpSchema arq8;
    arq8.domain = "core";
    arq8.name = "add_rmsnorm_rwht_quant_a8";
    arq8.since_version = 2;
    arq8.min_inputs = 3;
    arq8.max_inputs = 3;
    arq8.min_outputs = 4;
    arq8.max_outputs = 4;
    arq8.inputs = {
        {"h", dtype_bit(DType::BF16), false, false},
        {"delta", dtype_bit(DType::BF16), false, false},
        {"w_norm", dtype_bit(DType::BF16), false, false},
    };
    arq8.outputs = {
        {"h_out", dtype_bit(DType::BF16), false, false},
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
    };
    arq8.attrs = {
        {"eps", AttrKind::F64, false, true, 1e-6},
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
        {"bf16_round", AttrKind::Bool, false, true, false},
    };
    arq8.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    arq8.verify = [validate_q_attrs](const OpCallView& c) {
        const TensorDesc& h = c.inputs[0];
        const TensorDesc& d = c.inputs[1];
        const TensorDesc& wn = c.inputs[2];
        if ((h.rank != 2 && h.rank != 3) || !h.same_shape_and_dtype(d) || wn.rank != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.add_rmsnorm_rwht_quant_a8@v2: shape/dtype mismatch");
        }
        const int64_t k_dim = h.dims[h.rank - 1];
        if (wn.dims[0] != k_dim) {
            return Status::error(StatusCode::VerifyFailed, "core.add_rmsnorm_rwht_quant_a8@v2: w_norm length mismatch");
        }
        size_t numel = 0;
        if (Status st = h.numel(numel); !st) return st;
        int64_t w_g = 0, eff_ag = 0, sum_g = 0, rb = 0;
        if (Status st = validate_q_attrs(k_dim, c.attrs, w_g, eff_ag, sum_g, rb, true, "core.add_rmsnorm_rwht_quant_a8@v2"); !st) return st;
        const int64_t m_dim = static_cast<int64_t>(numel / static_cast<size_t>(k_dim));
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 4 ||
                !h.same_shape_and_dtype(c.explicit_outputs[0]) ||
                !TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / 4}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                !TensorDesc::make_dense(DType::FP32, {m_dim, k_dim / eff_ag}).same_shape_and_dtype(c.explicit_outputs[2]) ||
                !TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / sum_g}).same_shape_and_dtype(c.explicit_outputs[3])) {
                return Status::error(StatusCode::VerifyFailed, "core.add_rmsnorm_rwht_quant_a8@v2: output mismatch");
            }
        }
        return Status::ok();
    };
    arq8.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const TensorDesc& h = c.inputs[0];
        const int64_t k_dim = h.dims[h.rank - 1];
        size_t numel = 0;
        (void)h.numel(numel);
        const int64_t m_dim = static_cast<int64_t>(numel / static_cast<size_t>(k_dim));
        const int64_t w_g = c.attrs.get_i64("group_size", 32);
        const int64_t raw_ag = c.attrs.get_i64("act_group_size", 32);
        const int64_t eff_ag = (raw_ag <= 0) ? k_dim : raw_ag;
        const int64_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
        out.clear();
        out.push_back(h);
        out.push_back(TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / 4}));
        out.push_back(TensorDesc::make_dense(DType::FP32, {m_dim, k_dim / eff_ag}));
        out.push_back(TensorDesc::make_dense(DType::INT32, {m_dim, k_dim / sum_g}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(arq8)); !st) return st;

    // Additive v2 op: core.linear_i4_w4a8_gu_silu_q8@v2 fuses Gate+Up+SiLU*Mul -> RWHT-128 -> A8 quant.
    OpSchema guq;
    guq.domain = "core";
    guq.name = "linear_i4_w4a8_gu_silu_q8";
    guq.since_version = 2;
    guq.min_inputs = 7;
    guq.max_inputs = 7;
    guq.min_outputs = 3;
    guq.max_outputs = 3;
    guq.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
        {"wg", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsg", dtype_bit(DType::FP16), false, false},
        {"wu", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsu", dtype_bit(DType::FP16), false, false},
    };
    guq.outputs = {
        {"ox_q", dtype_bit(DType::INT32), false, false},
        {"ox_scale", dtype_bit(DType::FP32), false, false},
        {"ox_sum", dtype_bit(DType::INT32), false, false},
    };
    guq.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"out_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"out_act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"out_rot_block", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"out_rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
    };
    guq.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    guq.verify = [verify_preq_inputs](const OpCallView& c) {
        int64_t m = 0, k = 0, wg = 0, ag = 0, sg = 0;
        if (Status st = verify_preq_inputs(c.inputs[0], c.inputs[1], c.inputs[2], c.inputs[3], c.inputs[4], c.attrs, m, k, wg, ag, sg, "core.linear_i4_w4a8_gu_silu_q8@v2"); !st) return st;
        if (m != 1) return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_gu_silu_q8@v2: requires M=1");
        if (Status st = verify_preq_inputs(c.inputs[0], c.inputs[1], c.inputs[2], c.inputs[5], c.inputs[6], c.attrs, m, k, wg, ag, sg, "core.linear_i4_w4a8_gu_silu_q8@v2"); !st) return st;
        const int64_t n = c.inputs[3].dims[0];
        if (n != c.inputs[5].dims[0] || (n % 32) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_gu_silu_q8@v2: gate/up N mismatch or unaligned");
        }
        const int64_t owg = c.attrs.get_i64("out_group_size", 32);
        const int64_t oag = c.attrs.get_i64("out_act_group_size", 128);
        const int64_t orb = c.attrs.get_i64("out_rot_block", 128);
        if ((oag != 32 && oag != 128) || (orb != 0 && (orb != 128 || (n % 128) != 0))) {
            return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_gu_silu_q8@v2: invalid out_act_group_size/out_rot_block");
        }
        const int64_t osg = (owg < oag) ? owg : oag;
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 3 ||
                !TensorDesc::make_dense(DType::INT32, {1, n / 4}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                !TensorDesc::make_dense(DType::FP32, {1, n / oag}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                !TensorDesc::make_dense(DType::INT32, {1, n / osg}).same_shape_and_dtype(c.explicit_outputs[2])) {
                return Status::error(StatusCode::VerifyFailed, "core.linear_i4_w4a8_gu_silu_q8@v2: output mismatch");
            }
        }
        return Status::ok();
    };
    guq.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const int64_t n = c.inputs[3].dims[0];
        const int64_t owg = c.attrs.get_i64("out_group_size", 32);
        const int64_t oag = c.attrs.get_i64("out_act_group_size", 128);
        const int64_t osg = (owg < oag) ? owg : oag;
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::INT32, {1, n / 4}));
        out.push_back(TensorDesc::make_dense(DType::FP32, {1, n / oag}));
        out.push_back(TensorDesc::make_dense(DType::INT32, {1, n / osg}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(guq)); !st) return st;

    // Additive v2 op: core.split_axis@v2 splits a dense tensor along `axis` by `sizes[]`.
    // Reused by gated attention ([M, H, 2*D] -> Q, G), fused QKV, linear-attn splits, etc.
    OpSchema spl;
    spl.domain = "core";
    spl.name = "split_axis";
    spl.since_version = 2;
    spl.min_inputs = 1;
    spl.max_inputs = 1;
    spl.min_outputs = 2;
    spl.max_outputs = 8;
    spl.inputs = {{"x", kAllDenseDTypes, false, false}};
    spl.outputs = {
        {"y0", kAllDenseDTypes, false, false},
        {"y1", kAllDenseDTypes, false, false},
        {"y2", kAllDenseDTypes, true, false},
        {"y3", kAllDenseDTypes, true, false},
        {"y4", kAllDenseDTypes, true, false},
        {"y5", kAllDenseDTypes, true, false},
        {"y6", kAllDenseDTypes, true, false},
        {"y7", kAllDenseDTypes, true, false},
    };
    spl.attrs = {
        {"axis", AttrKind::I64, true, false, {}},
        {"sizes", AttrKind::I64Array, true, false, {}},
    };
    spl.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    auto resolve_split = [](const OpCallView& c, int64_t& axis_out, const std::vector<int64_t>*& sizes_out) -> Status {
        const TensorDesc& x = c.inputs[0];
        if (x.rank == 0 || x.layout != LayoutKind::DenseContiguous) {
            return Status::error(StatusCode::VerifyFailed, "core.split_axis@v2: x must be dense contiguous rank >= 1");
        }
        int64_t axis = c.attrs.get_i64("axis", 0);
        if (axis < 0) axis += static_cast<int64_t>(x.rank);
        if (axis < 0 || axis >= static_cast<int64_t>(x.rank)) {
            return Status::error(StatusCode::VerifyFailed, "core.split_axis@v2: axis out of range");
        }
        const auto* sizes = c.attrs.get_i64_array("sizes");
        if (!sizes || sizes->size() < 2 || sizes->size() > 8) {
            return Status::error(StatusCode::VerifyFailed, "core.split_axis@v2: sizes must have 2..8 entries");
        }
        int64_t total = 0;
        for (int64_t sz : *sizes) {
            if (sz <= 0) return Status::error(StatusCode::VerifyFailed, "core.split_axis@v2: split sizes must be > 0");
            total += sz;
        }
        if (total != x.dims[static_cast<size_t>(axis)]) {
            return Status::error(StatusCode::VerifyFailed, "core.split_axis@v2: sum(sizes) must equal x.dims[axis]");
        }
        axis_out = axis;
        sizes_out = sizes;
        return Status::ok();
    };
    spl.verify = [resolve_split](const OpCallView& c) {
        int64_t axis = 0;
        const std::vector<int64_t>* sizes = nullptr;
        if (Status st = resolve_split(c, axis, sizes); !st) return st;
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != sizes->size()) {
                return Status::error(StatusCode::VerifyFailed, "core.split_axis@v2: output count must match sizes length");
            }
            const TensorDesc& x = c.inputs[0];
            for (size_t i = 0; i < sizes->size(); ++i) {
                std::vector<int64_t> sh(x.dims.begin(), x.dims.begin() + x.rank);
                sh[static_cast<size_t>(axis)] = (*sizes)[i];
                if (!TensorDesc::make_dense_vec(x.dtype, sh, x.align_bytes).same_shape_and_dtype(c.explicit_outputs[i])) {
                    return Status::error(StatusCode::VerifyFailed, "core.split_axis@v2: output shape/dtype mismatch");
                }
            }
        }
        return Status::ok();
    };
    spl.infer_outputs = [resolve_split](const OpCallView& c, std::vector<TensorDesc>& out) {
        int64_t axis = 0;
        const std::vector<int64_t>* sizes = nullptr;
        if (Status st = resolve_split(c, axis, sizes); !st) return st;
        const TensorDesc& x = c.inputs[0];
        out.clear();
        out.reserve(sizes->size());
        for (int64_t sz : *sizes) {
            std::vector<int64_t> sh(x.dims.begin(), x.dims.begin() + x.rank);
            sh[static_cast<size_t>(axis)] = sz;
            out.push_back(TensorDesc::make_dense_vec(x.dtype, sh, x.align_bytes));
        }
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(spl)); !st) return st;

    // Additive v2 op: core.sigmoid_mul@v2 computes y = a * sigmoid(b) in FP32.
    // Supports same-shape elementwise gating and trailing-dim-1 broadcast (per-head gating).
    OpSchema smul;
    smul.domain = "core";
    smul.name = "sigmoid_mul";
    smul.since_version = 2;
    smul.min_inputs = 2;
    smul.max_inputs = 2;
    smul.min_outputs = 1;
    smul.max_outputs = 1;
    smul.inputs = {
        {"a", kFloatDTypes, false, false},
        {"b", kFloatDTypes, false, false},
    };
    smul.outputs = {{"y", kFloatDTypes, false, false}};
    smul.aliasing_hints = {{0, 0}};
    smul.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    smul.verify = [](const OpCallView& c) {
        const TensorDesc& a = c.inputs[0];
        const TensorDesc& b = c.inputs[1];
        if (a.dtype != b.dtype || a.rank == 0 || a.rank != b.rank) {
            return Status::error(StatusCode::VerifyFailed, "core.sigmoid_mul@v2: a/b must share rank and dtype");
        }
        for (uint32_t i = 0; i + 1 < a.rank; ++i) {
            if (a.dims[i] != b.dims[i]) {
                return Status::error(StatusCode::VerifyFailed, "core.sigmoid_mul@v2: leading dims must match");
            }
        }
        if (b.dims[a.rank - 1] != a.dims[a.rank - 1] && b.dims[a.rank - 1] != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.sigmoid_mul@v2: b last dim must match a or equal 1");
        }
        if (!c.explicit_outputs.empty() && !a.same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.sigmoid_mul@v2: output must match a");
        }
        return Status::ok();
    };
    smul.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(c.inputs[0]);
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(smul)); !st) return st;

    // Additive v2 op: core.moe_topk_route@v2 computes general MoE top-k routing.
    // Supports sigmoid/softmax scoring, optional additive score correction bias (used
    // strictly for top-k selection, while weights gather unbiased scores), optional
    // top-k renormalization, and route_scale.
    OpSchema mroute;
    mroute.domain = "core";
    mroute.name = "moe_topk_route";
    mroute.since_version = 2;
    mroute.min_inputs = 1;
    mroute.max_inputs = 2;
    mroute.min_outputs = 2;
    mroute.max_outputs = 2;
    mroute.inputs = {
        {"logits", kFloatDTypes, false, false},
        {"bias", kFloatDTypes, true, false},
    };
    mroute.outputs = {
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"topk_weights", dtype_bit(DType::FP32), false, false},
    };
    mroute.attrs = {
        {"top_k", AttrKind::I64, true, false, {}},
        {"score_fn", AttrKind::String, false, true, std::string("softmax")},
        {"norm_topk_prob", AttrKind::Bool, false, true, true},
        {"route_scale", AttrKind::F64, false, true, 1.0},
        {"norm_eps", AttrKind::F64, false, true, 1e-20},
    };
    mroute.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mroute.verify = [](const OpCallView& c) {
        const TensorDesc& l = c.inputs[0];
        if (l.rank != 2 || l.dims[0] <= 0 || l.dims[1] <= 0 || l.dims[1] > 1024) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_topk_route@v2: logits must be [M, E] with 1 <= E <= 1024");
        }
        const int64_t top_k = c.attrs.get_i64("top_k", 0);
        if (top_k <= 0 || top_k > l.dims[1] || top_k > 32) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_topk_route@v2: top_k must be in [1, min(E, 32)]");
        }
        const std::string_view sf = c.attrs.get_string("score_fn", "softmax");
        if (sf != "softmax" && sf != "sigmoid") {
            return Status::error(StatusCode::VerifyFailed, "core.moe_topk_route@v2: score_fn must be 'softmax' or 'sigmoid'");
        }
        if (c.inputs.size() == 2) {
            const TensorDesc& b = c.inputs[1];
            if (b.rank != 1 || b.dims[0] != l.dims[1] || (b.dtype != DType::FP32 && b.dtype != l.dtype)) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_topk_route@v2: bias must be FP32/logits-dtype [E]");
            }
        }
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 2 ||
                !TensorDesc::make_dense(DType::INT32, {l.dims[0], top_k}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                !TensorDesc::make_dense(DType::FP32, {l.dims[0], top_k}).same_shape_and_dtype(c.explicit_outputs[1])) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_topk_route@v2: output shape/dtype mismatch");
            }
        }
        return Status::ok();
    };
    mroute.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const int64_t m = c.inputs[0].dims[0];
        const int64_t k = c.attrs.get_i64("top_k", 1);
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::INT32, {m, k}));
        out.push_back(TensorDesc::make_dense(DType::FP32, {m, k}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mroute)); !st) return st;

    // Additive v2 op: core.moe_align_sort@v2 groups [M, K] expert assignments into CSR
    // arrays (sorted_tok_slot [M*K], expert_offsets [E+1]) on GPU without host sync.
    OpSchema malign;
    malign.domain = "core";
    malign.name = "moe_align_sort";
    malign.since_version = 2;
    malign.min_inputs = 1;
    malign.max_inputs = 1;
    malign.min_outputs = 2;
    malign.max_outputs = 2;
    malign.inputs = {{"topk_ids", dtype_bit(DType::INT32), false, false}};
    malign.outputs = {
        {"sorted_tok_slot", dtype_bit(DType::INT32), false, false},
        {"expert_offsets", dtype_bit(DType::INT32), false, false},
    };
    malign.attrs = {{"num_experts", AttrKind::I64, true, false, {}}};
    malign.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    malign.verify = [](const OpCallView& c) {
        const TensorDesc& ids = c.inputs[0];
        const int64_t ne = c.attrs.get_i64("num_experts", 0);
        if (ids.rank != 2 || ids.dims[0] <= 0 || ids.dims[1] <= 0 || ne <= 0 || ne > 1024) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_align_sort@v2: invalid topk_ids or num_experts (1..1024)");
        }
        const int64_t total = ids.dims[0] * ids.dims[1];
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 2 ||
                !TensorDesc::make_dense(DType::INT32, {total}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                !TensorDesc::make_dense(DType::INT32, {ne + 1}).same_shape_and_dtype(c.explicit_outputs[1])) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_align_sort@v2: output shape/dtype mismatch");
            }
        }
        return Status::ok();
    };
    malign.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const int64_t total = c.inputs[0].dims[0] * c.inputs[0].dims[1];
        const int64_t ne = c.attrs.get_i64("num_experts", 1);
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::INT32, {total}));
        out.push_back(TensorDesc::make_dense(DType::INT32, {ne + 1}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(malign)); !st) return st;

    // Additive v2 op: core.moe_page_remap@v2 resolves routed expert IDs against
    // a per-layer device LRU table, copies misses from mapped pinned host RAM
    // into stacked VRAM pool planes, and outputs remapped slot IDs.
    // Intentionally non-Pure so DCE retains the side-effecting VRAM/LRU updates.
    OpSchema mpage;
    mpage.domain = "core";
    mpage.name = "moe_page_remap";
    mpage.since_version = 2;
    mpage.min_inputs = 5;
    mpage.max_inputs = 5;
    mpage.min_outputs = 1;
    mpage.max_outputs = 1;
    mpage.inputs = {
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"host_layer", dtype_bit(DType::INT32), false, false},
        {"vram_layer", dtype_bit(DType::INT32), false, true},
        {"plane_meta", dtype_bit(DType::INT32), false, false},
        {"state", dtype_bit(DType::INT32), false, true},
    };
    mpage.outputs = {
        {"slot_ids", dtype_bit(DType::INT32), false, false},
    };
    mpage.attrs = {
        {"num_experts", AttrKind::I64, true, false, {}},
        {"n_total", AttrKind::I64, true, false, {}},
        {"max_moves", AttrKind::I64, true, false, {}},
        {"num_planes", AttrKind::I64, false, true, static_cast<int64_t>(6)},
        {"splits", AttrKind::I64, false, true, static_cast<int64_t>(4)},
        {"src_total_u4", AttrKind::I64, true, false, {}},
        {"dst_total_u4", AttrKind::I64, true, false, {}},
    };
    mpage.flags = OpFlags::HipGraphSafe;
    mpage.verify = [](const OpCallView& c) {
        const TensorDesc& ids = c.inputs[0];
        const int64_t ne = c.attrs.get_i64("num_experts", 0);
        const int64_t nt = c.attrs.get_i64("n_total", 0);
        const int64_t mm = c.attrs.get_i64("max_moves", 0);
        const int64_t np = c.attrs.get_i64("num_planes", 6);
        const int64_t sp = c.attrs.get_i64("splits", 4);
        const int64_t su = c.attrs.get_i64("src_total_u4", 0);
        const int64_t du = c.attrs.get_i64("dst_total_u4", 0);
        if (ids.rank != 2 || ids.dims[0] <= 0 || ids.dims[1] <= 0 ||
            ne <= 0 || ne > 1024 || nt <= 0 || nt > ne ||
            mm <= 0 || mm > ne || np <= 0 || np > 16 || sp <= 0 || sp > 64 ||
            su <= 0 || du <= 0) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap@v2: invalid shape or attrs");
        }
        if (c.inputs[3].rank != 1 || c.inputs[3].dims[0] < np * 7) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap@v2: plane_meta too small");
        }
        if (c.inputs[4].rank != 1 || c.inputs[4].dims[0] < (3 * ne + 2 * nt + 5)) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap@v2: state buffer too small");
        }
        if (!c.explicit_outputs.empty()) {
            if (c.explicit_outputs.size() != 1 ||
                !ids.same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap@v2: output shape/dtype mismatch");
            }
        }
        return Status::ok();
    };
    mpage.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(c.inputs[0]);
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mpage)); !st) return st;

    // Additive v2 op: core.moe_nvfp4_w13_silu@v2 computes native lossless NVFP4
    // (E2M1 + E4M3 g16 + per-expert outer) interleaved gate/up + optional softcapped SwiGLU.
    OpSchema mnv13;
    mnv13.domain = "core";
    mnv13.name = "moe_nvfp4_w13_silu";
    mnv13.since_version = 2;
    mnv13.min_inputs = 6;
    mnv13.max_inputs = 6;
    mnv13.min_outputs = 1;
    mnv13.max_outputs = 1;
    mnv13.inputs = {
        {"xq", dtype_bit(DType::INT32), false, false},
        {"xs", dtype_bit(DType::FP32), false, false},
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"w13", dtype_bit(DType::NVFP4), false, false},
        {"ws13", dtype_bit(DType::FP8_E4M3), false, false},
        {"outer", dtype_bit(DType::FP32), false, false},
    };
    mnv13.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
    mnv13.attrs = {
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"gate_softcap", AttrKind::F64, false, true, 0.0},
        {"up_softcap", AttrKind::F64, false, true, 0.0},
    };
    mnv13.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mnv13.verify = [](const OpCallView& c) {
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        const TensorDesc& ids = c.inputs[2];
        const TensorDesc& w = c.inputs[3];
        const TensorDesc& ws = c.inputs[4];
        const TensorDesc& o = c.inputs[5];
        if (xq.rank != 2 || xs.rank != 2 || ids.rank != 2 || w.rank != 3 || ws.rank != 3 || o.rank != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_w13_silu@v2: rank mismatch");
        }
        const int64_t M = xq.dims[0], K = xq.dims[1] * 4, E = w.dims[0], N = w.dims[1];
        if (M <= 0 || ids.dims[0] != M || ids.dims[1] <= 0 || (N % 2) != 0 || (K % 64) != 0 ||
            w.dims[2] != K || ws.dims[0] != E || ws.dims[1] != N || ws.dims[2] != K / 16 || o.dims[0] != E) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_w13_silu@v2: shape mismatch");
        }
        const int64_t ag = c.attrs.get_i64("act_group_size", 32);
        if (ag != 32 && ag != 128 && ag != K) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_w13_silu@v2: act_group_size must be 32, 128, or K");
        }
        if (xs.dims[0] != M || xs.dims[1] != K / ag) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_w13_silu@v2: xs shape mismatch");
        }
        return Status::ok();
    };
    mnv13.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[2].dims[0], c.inputs[2].dims[1], c.inputs[3].dims[1] / 2}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mnv13)); !st) return st;

    // Additive v2 op: core.moe_nvfp4_w2_reduce@v2 computes native lossless NVFP4 down
    // projection with fused weighted top-k reduction -> BF16 [M, H].
    OpSchema mnv2;
    mnv2.domain = "core";
    mnv2.name = "moe_nvfp4_w2_reduce";
    mnv2.since_version = 2;
    mnv2.min_inputs = 7;
    mnv2.max_inputs = 7;
    mnv2.min_outputs = 1;
    mnv2.max_outputs = 1;
    mnv2.inputs = {
        {"xq", dtype_bit(DType::INT32), false, false},
        {"xs", dtype_bit(DType::FP32), false, false},
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"topk_weights", dtype_bit(DType::FP32), false, false},
        {"w2", dtype_bit(DType::NVFP4), false, false},
        {"ws2", dtype_bit(DType::FP8_E4M3), false, false},
        {"outer", dtype_bit(DType::FP32), false, false},
    };
    mnv2.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
    mnv2.attrs = {{"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)}};
    mnv2.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mnv2.verify = [](const OpCallView& c) {
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        const TensorDesc& ids = c.inputs[2];
        const TensorDesc& wt = c.inputs[3];
        const TensorDesc& w = c.inputs[4];
        const TensorDesc& ws = c.inputs[5];
        const TensorDesc& o = c.inputs[6];
        if (xq.rank != 3 || xs.rank != 3 || ids.rank != 2 || wt.rank != 2 || w.rank != 3 || ws.rank != 3 || o.rank != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_w2_reduce@v2: rank mismatch");
        }
        const int64_t M = ids.dims[0], tk = ids.dims[1], K = xq.dims[2] * 4, E = w.dims[0], H = w.dims[1];
        if (xq.dims[0] != M || xq.dims[1] != tk || wt.dims[0] != M || wt.dims[1] != tk ||
            (K % 64) != 0 || w.dims[2] != K || ws.dims[0] != E || ws.dims[1] != H || ws.dims[2] != K / 16 || o.dims[0] != E) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_w2_reduce@v2: shape mismatch");
        }
        const int64_t ag = c.attrs.get_i64("act_group_size", 32);
        if (ag != 32 && ag != 128 && ag != K) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_w2_reduce@v2: act_group_size must be 32, 128, or K");
        }
        if (xs.dims[0] != M || xs.dims[1] != tk || xs.dims[2] != K / ag) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_w2_reduce@v2: xs shape mismatch");
        }
        return Status::ok();
    };
    mnv2.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[2].dims[0], c.inputs[4].dims[1]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mnv2)); !st) return st;

    // Additive v2 op: core.moe_nvfp4_bf16_wmma@v2 runs fused grouped lossless
    // NVFP4 -> BF16 WMMA prefill (align_sort + W13 SoftcappedSwiGLU + W2 + reduce).
    OpSchema mnv_wmma;
    mnv_wmma.domain = "core";
    mnv_wmma.name = "moe_nvfp4_bf16_wmma";
    mnv_wmma.since_version = 2;
    mnv_wmma.min_inputs = 9;
    mnv_wmma.max_inputs = 9;
    mnv_wmma.min_outputs = 1;
    mnv_wmma.max_outputs = 1;
    mnv_wmma.inputs = {
        {"x", dtype_bit(DType::BF16), false, false},
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"topk_weights", dtype_bit(DType::FP32), false, false},
        {"w13", dtype_bit(DType::NVFP4), false, false},
        {"ws13", dtype_bit(DType::FP8_E4M3), false, false},
        {"wo13", dtype_bit(DType::FP32), false, false},
        {"w2", dtype_bit(DType::NVFP4), false, false},
        {"ws2", dtype_bit(DType::FP8_E4M3), false, false},
        {"wo2", dtype_bit(DType::FP32), false, false},
    };
    mnv_wmma.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
    mnv_wmma.attrs = {
        {"gate_softcap", AttrKind::F64, false, true, 0.0},
        {"up_softcap", AttrKind::F64, false, true, 0.0},
    };
    mnv_wmma.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mnv_wmma.verify = [](const OpCallView& c) {
        const TensorDesc& x = c.inputs[0];
        const TensorDesc& ids = c.inputs[1];
        const TensorDesc& wt = c.inputs[2];
        const TensorDesc& w13 = c.inputs[3];
        const TensorDesc& ws13 = c.inputs[4];
        const TensorDesc& wo13 = c.inputs[5];
        const TensorDesc& w2 = c.inputs[6];
        const TensorDesc& ws2 = c.inputs[7];
        const TensorDesc& wo2 = c.inputs[8];
        if (x.rank != 2 || ids.rank != 2 || wt.rank != 2 ||
            w13.rank != 3 || ws13.rank != 3 || wo13.rank != 1 ||
            w2.rank != 3 || ws2.rank != 3 || wo2.rank != 1) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_bf16_wmma@v2: rank mismatch");
        }
        const int64_t M = x.dims[0], K = x.dims[1], tk = ids.dims[1];
        const int64_t E = w13.dims[0], N13 = w13.dims[1], I = N13 / 2, H = w2.dims[1];
        if (M <= 0 || tk <= 0 || E <= 0 || ids.dims[0] != M || wt.dims[0] != M || wt.dims[1] != tk ||
            (N13 % 2) != 0 || (K % 64) != 0 || (I % 64) != 0 ||
            w13.dims[2] != K || ws13.dims[0] != E || ws13.dims[1] != N13 || ws13.dims[2] != K / 16 || wo13.dims[0] != E ||
            w2.dims[0] != E || w2.dims[2] != I || ws2.dims[0] != E || ws2.dims[1] != H || ws2.dims[2] != I / 16 || wo2.dims[0] != E) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_nvfp4_bf16_wmma@v2: shape mismatch");
        }
        return Status::ok();
    };
    mnv_wmma.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[6].dims[1]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mnv_wmma)); !st) return st;

    // Additive v2 op: core.inkling_moe_i8_wmma@v2 runs fused grouped per-row
    // INT8 WMMA prefill for Inkling L20-23 (quant + align_sort + W13 SoftcappedSwiGLU + quant + W2 + reduce).
    OpSchema mi8_wmma;
    mi8_wmma.domain = "core";
    mi8_wmma.name = "inkling_moe_i8_wmma";
    mi8_wmma.since_version = 2;
    mi8_wmma.min_inputs = 7;
    mi8_wmma.max_inputs = 7;
    mi8_wmma.min_outputs = 1;
    mi8_wmma.max_outputs = 1;
    mi8_wmma.inputs = {
        {"x", dtype_bit(DType::BF16), false, false},
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"topk_weights", dtype_bit(DType::FP32), false, false},
        {"w13", dtype_bit(DType::INT8), false, false},
        {"ws13", dtype_bit(DType::FP16), false, false},
        {"w2", dtype_bit(DType::INT8), false, false},
        {"ws2", dtype_bit(DType::FP16), false, false},
    };
    mi8_wmma.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
    mi8_wmma.attrs = {
        {"gate_softcap", AttrKind::F64, false, true, 4.0},
        {"up_softcap", AttrKind::F64, false, true, 25.0},
    };
    mi8_wmma.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mi8_wmma.verify = [](const OpCallView& c) {
        const TensorDesc& x = c.inputs[0];
        const TensorDesc& ids = c.inputs[1];
        const TensorDesc& wt = c.inputs[2];
        const TensorDesc& w13 = c.inputs[3];
        const TensorDesc& ws13 = c.inputs[4];
        const TensorDesc& w2 = c.inputs[5];
        const TensorDesc& ws2 = c.inputs[6];
        if (x.rank != 2 || ids.rank != 2 || wt.rank != 2 ||
            w13.rank != 3 || ws13.rank != 2 || w2.rank != 3 || ws2.rank != 2) {
            return Status::error(StatusCode::VerifyFailed, "core.inkling_moe_i8_wmma@v2: rank mismatch");
        }
        const int64_t M = x.dims[0], K = x.dims[1], tk = ids.dims[1];
        const int64_t E = w13.dims[0], N13 = w13.dims[1], I = N13 / 2, H = w2.dims[1];
        if (M <= 0 || tk <= 0 || E <= 0 || ids.dims[0] != M || wt.dims[0] != M || wt.dims[1] != tk ||
            (N13 % 128) != 0 || (H % 128) != 0 || (K % 128) != 0 || (I % 128) != 0 ||
            w13.dims[2] != K || ws13.dims[0] != E || ws13.dims[1] != N13 ||
            w2.dims[0] != E || w2.dims[2] != I || ws2.dims[0] != E || ws2.dims[1] != H) {
            return Status::error(StatusCode::VerifyFailed, "core.inkling_moe_i8_wmma@v2: shape mismatch");
        }
        return Status::ok();
    };
    mi8_wmma.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[5].dims[1]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mi8_wmma)); !st) return st;

    // -----------------------------------------------------------------------
    // Inkling-2-Mini (inkling2_loop) additive v2 ops
    // -----------------------------------------------------------------------
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_attn_res"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 4;
        s.inputs = {
            {"s0", dtype_bit(DType::FP32), false, false},
            {"s1", dtype_bit(DType::FP32), false, false},
            {"s2", dtype_bit(DType::FP32), false, false},
            {"s3", dtype_bit(DType::FP32), false, false},
            {"s4", dtype_bit(DType::FP32), false, false},
            {"q",  dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {
            {"o0", dtype_bit(DType::FP32), false, false},
            {"o1", dtype_bit(DType::FP32), true, false},
            {"o2", dtype_bit(DType::FP32), true, false},
            {"o3", dtype_bit(DType::FP32), true, false},
        };
        s.attrs = {
            {"num_sources", AttrKind::I64, true, false, {}},
            {"nq", AttrKind::I64, false, true, static_cast<int64_t>(1)},
            {"eps", AttrKind::F64, false, true, 1e-6},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const int64_t ns = c.attrs.get_i64("num_sources", 0);
            const int64_t nq = c.attrs.get_i64("nq", 1);
            if (ns < 1 || ns > 5 || nq < 1 || nq > 4) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_attn_res@v2: num_sources in 1..5, nq in 1..4");
            }
            const TensorDesc& s0 = c.inputs[0];
            if (s0.rank != 2 || s0.dims[0] <= 0 || s0.dims[1] <= 0) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_attn_res@v2: sources must be FP32 [M, H]");
            }
            for (int i = 1; i < 5; ++i) {
                if (!c.inputs[i].same_shape_and_dtype(s0)) {
                    return Status::error(StatusCode::VerifyFailed, "core.inkling_attn_res@v2: source shape mismatch");
                }
            }
            const TensorDesc& q = c.inputs[5];
            if (q.rank != 2 || q.dims[0] != nq || q.dims[1] != s0.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_attn_res@v2: q must be FP32 [nq, H]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const int64_t nq = c.attrs.get_i64("nq", 1);
            out.clear();
            for (int64_t i = 0; i < nq; ++i) {
                out.push_back(TensorDesc::make_dense(DType::FP32, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            }
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_msg_gate"; s.since_version = 2;
        s.min_inputs = 5; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"hs", dtype_bit(DType::FP32), false, false},
            {"msg", dtype_bit(DType::FP32), false, false},
            {"down_w", dtype_bit(DType::BF16), false, false},
            {"forget_w", dtype_bit(DType::FP32), false, false},
            {"gain_w", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"out", dtype_bit(DType::FP32), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& h = c.inputs[0], &msg = c.inputs[1], &dw = c.inputs[2], &fw = c.inputs[3], &gw = c.inputs[4];
            if (h.rank != 2 || !msg.same_shape_and_dtype(h) || h.dims[1] > 2304) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_msg_gate@v2: hs/msg must be FP32 [M, H<=2304]");
            }
            const int64_t H = h.dims[1], R = dw.dims[0];
            if (dw.rank != 2 || dw.dims[1] != 2 * H || R <= 0 || R > 64 ||
                fw.rank != 2 || fw.dims[0] != H || fw.dims[1] != R || !gw.same_shape_and_dtype(fw)) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_msg_gate@v2: weight shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({TensorDesc::make_dense(DType::FP32, {c.inputs[0].dims[0], c.inputs[0].dims[1]})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_shortconv"; s.since_version = 2;
        s.min_inputs = 4; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w_stat", dtype_bit(DType::FP32), false, false},
            {"state", dtype_bit(DType::FP32), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
            {"dyn_w", dtype_bit(DType::BF16), true, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"dynamic", AttrKind::Bool, false, true, false},
            {"head_dim", AttrKind::I64, false, true, static_cast<int64_t>(128)},
            {"n_heads", AttrKind::I64, false, true, static_cast<int64_t>(8)},
        };
        s.flags = OpFlags::HipGraphSafe; // mutates state in-place
        s.verify = [](const OpCallView& c) {
            const bool dyn = c.attrs.get_bool("dynamic", false);
            const TensorDesc& x = c.inputs[0], &ws = c.inputs[1], &st = c.inputs[2], &pos = c.inputs[3];
            if (x.rank != 2 || st.rank != 2 || pos.rank != 1 || pos.dims[0] != x.dims[0] || st.dims[1] != x.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_shortconv@v2: shape mismatch");
            }
            if ((st.dims[0] & (st.dims[0] - 1)) != 0 || st.dims[0] < 4) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_shortconv@v2: state_w must be pow2 >= 4");
            }
            if (!dyn) {
                if (ws.rank != 2 || ws.dims[0] != x.dims[1] || ws.dims[1] != 4) {
                    return Status::error(StatusCode::VerifyFailed, "core.inkling_shortconv@v2: static w_stat must be [C, 4]");
                }
            } else {
                if (c.inputs.size() != 5 || ws.rank != 2 || ws.dims[0] != 4 || ws.dims[1] != x.dims[1]) {
                    return Status::error(StatusCode::VerifyFailed, "core.inkling_shortconv@v2: dynamic needs w_stat [4, C] + dyn_w");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_norm_clip"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"scale", dtype_bit(DType::BF16), false, false},
            {"pos", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"mode", AttrKind::I64, false, true, static_cast<int64_t>(0)},
            {"use_scale", AttrKind::Bool, false, true, false},
            {"use_log", AttrKind::Bool, false, true, false},
            {"thresh", AttrKind::F64, false, true, 22.627416997969522},
            {"alpha", AttrKind::F64, false, true, 0.1},
            {"n_floor", AttrKind::F64, false, true, 8192.0},
            {"eps", AttrKind::F64, false, true, 1e-6},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            if (c.inputs[0].rank != 3 || c.inputs[2].rank != 1 || c.inputs[2].dims[0] != c.inputs[0].dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_norm_clip@v2: x [M,NH,D] and pos [M] required");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({c.inputs[0]});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_kv_append"; s.since_version = 2;
        s.min_inputs = 5; s.max_inputs = 5; s.min_outputs = 0; s.max_outputs = 0;
        s.inputs = {
            {"k", dtype_bit(DType::BF16), false, false},
            {"v", dtype_bit(DType::BF16), false, false},
            {"k_cache", dtype_bit(DType::BF16), false, true},
            {"v_cache", dtype_bit(DType::BF16), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
        };
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            if (c.inputs[0].rank != 3 || !c.inputs[0].same_shape_and_dtype(c.inputs[1]) ||
                c.inputs[2].rank != 3 || !c.inputs[2].same_shape_and_dtype(c.inputs[3]) ||
                c.inputs[4].rank != 1 || c.inputs[4].dims[0] != c.inputs[0].dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_kv_append@v2: shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView&, std::vector<TensorDesc>& out) {
            out.clear();
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_sdpa"; s.since_version = 2;
        s.min_inputs = 8; s.max_inputs = 10; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"q", dtype_bit(DType::BF16), false, false},
            {"k_cache", dtype_bit(DType::BF16), false, false},
            {"v_cache", dtype_bit(DType::BF16), false, false},
            {"rel", dtype_bit(DType::BF16), false, false},
            {"rel_proj", dtype_bit(DType::BF16), false, false},
            {"sinks", dtype_bit(DType::BF16), false, false},
            {"gate", dtype_bit(DType::BF16), false, false},
            {"pos", dtype_bit(DType::INT32), false, false},
            {"k_in", dtype_bit(DType::BF16), true, false},
            {"v_in", dtype_bit(DType::BF16), true, false},
        };
        s.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"sliding_window", AttrKind::I64, false, true, static_cast<int64_t>(0)},
            {"rel_extent", AttrKind::I64, false, true, static_cast<int64_t>(1024)},
            {"scaling", AttrKind::F64, false, true, 0.08838834764831845},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0], &kc = c.inputs[1], &rel = c.inputs[3], &rp = c.inputs[4];
            if (q.rank != 3 || q.dims[2] != 128 || kc.rank != 3 || kc.dims[2] != 128 ||
                rel.rank != 3 || rp.rank != 2 || rel.dims[2] != rp.dims[0] ||
                c.inputs[5].rank != 2 || c.inputs[6].rank != 2 || c.inputs[7].rank != 1 ||
                c.inputs.size() == 9u) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_sdpa@v2: shape mismatch");
            }
            if (c.inputs.size() >= 10u) {
                const TensorDesc& ki = c.inputs[8], &vi = c.inputs[9];
                if (ki.rank != 3 || vi.rank != 3 ||
                    ki.dims[0] != q.dims[0] || ki.dims[1] != kc.dims[1] || ki.dims[2] != 128 ||
                    vi.dims[0] != ki.dims[0] || vi.dims[1] != ki.dims[1] || vi.dims[2] != ki.dims[2]) {
                    return Status::error(StatusCode::VerifyFailed, "core.inkling_sdpa@v2: k_in/v_in shape mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& q = c.inputs[0];
            out.assign({TensorDesc::make_dense(DType::BF16, {q.dims[0], q.dims[1] * q.dims[2]})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_kv_append_i8"; s.since_version = 2;
        s.min_inputs = 7; s.max_inputs = 7; s.min_outputs = 0; s.max_outputs = 0;
        s.inputs = {
            {"k", dtype_bit(DType::BF16), false, false},
            {"v", dtype_bit(DType::BF16), false, false},
            {"k_cache", dtype_bit(DType::INT8), false, true},
            {"v_cache", dtype_bit(DType::INT8), false, true},
            {"k_scale", dtype_bit(DType::FP16), false, true},
            {"v_scale", dtype_bit(DType::FP16), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
        };
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& k = c.inputs[0], &kc = c.inputs[2], &ks = c.inputs[4];
            if (k.rank != 3 || k.dims[2] != 128 || !k.same_shape_and_dtype(c.inputs[1]) ||
                kc.rank != 3 || kc.dims[1] != k.dims[1] || kc.dims[2] != 128 || !kc.same_shape_and_dtype(c.inputs[3]) ||
                ks.rank != 3 || ks.dims[0] != kc.dims[0] || ks.dims[1] != kc.dims[1] || ks.dims[2] != 4 ||
                !ks.same_shape_and_dtype(c.inputs[5]) ||
                c.inputs[6].rank != 1 || c.inputs[6].dims[0] != k.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_kv_append_i8@v2: shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView&, std::vector<TensorDesc>& out) {
            out.clear();
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_sdpa_i8"; s.since_version = 2;
        s.min_inputs = 10; s.max_inputs = 12; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"q", dtype_bit(DType::BF16), false, false},
            {"k_cache", dtype_bit(DType::INT8), false, false},
            {"v_cache", dtype_bit(DType::INT8), false, false},
            {"k_scale", dtype_bit(DType::FP16), false, false},
            {"v_scale", dtype_bit(DType::FP16), false, false},
            {"rel", dtype_bit(DType::BF16), false, false},
            {"rel_proj", dtype_bit(DType::BF16), false, false},
            {"sinks", dtype_bit(DType::BF16), false, false},
            {"gate", dtype_bit(DType::BF16), false, false},
            {"pos", dtype_bit(DType::INT32), false, false},
            {"k_in", dtype_bit(DType::BF16), true, false},
            {"v_in", dtype_bit(DType::BF16), true, false},
        };
        s.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"sliding_window", AttrKind::I64, false, true, static_cast<int64_t>(0)},
            {"rel_extent", AttrKind::I64, false, true, static_cast<int64_t>(1024)},
            {"scaling", AttrKind::F64, false, true, 0.08838834764831845},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0], &kc = c.inputs[1], &ks = c.inputs[3];
            const TensorDesc& rel = c.inputs[5], &rp = c.inputs[6];
            if (q.rank != 3 || q.dims[2] != 128 || kc.rank != 3 || kc.dims[2] != 128 ||
                !kc.same_shape_and_dtype(c.inputs[2]) ||
                ks.rank != 3 || ks.dims[0] != kc.dims[0] || ks.dims[1] != kc.dims[1] || ks.dims[2] != 4 ||
                !ks.same_shape_and_dtype(c.inputs[4]) ||
                rel.rank != 3 || rp.rank != 2 || rel.dims[2] != rp.dims[0] ||
                c.inputs[7].rank != 2 || c.inputs[8].rank != 2 || c.inputs[9].rank != 1 ||
                c.inputs.size() == 11u) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_sdpa_i8@v2: shape mismatch");
            }
            if (c.inputs.size() >= 12u) {
                const TensorDesc& ki = c.inputs[10], &vi = c.inputs[11];
                if (ki.rank != 3 || vi.rank != 3 ||
                    ki.dims[0] != q.dims[0] || ki.dims[1] != kc.dims[1] || ki.dims[2] != 128 ||
                    vi.dims[0] != ki.dims[0] || vi.dims[1] != ki.dims[1] || vi.dims[2] != ki.dims[2]) {
                    return Status::error(StatusCode::VerifyFailed, "core.inkling_sdpa_i8@v2: k_in/v_in shape mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& q = c.inputs[0];
            out.assign({TensorDesc::make_dense(DType::BF16, {q.dims[0], q.dims[1] * q.dims[2]})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_shortconv_res"; s.since_version = 2;
        s.min_inputs = 4; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w_stat", dtype_bit(DType::FP32), false, false},
            {"state", dtype_bit(DType::FP32), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
            {"res", dtype_bit(DType::FP32), true, false},
        };
        s.outputs = {{"y", dtype_bit(DType::FP32), false, false}};
        s.attrs = {
            {"round_bf16", AttrKind::Bool, false, true, false},
        };
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            if (c.inputs[0].rank != 2 || c.inputs[0].dims[0] < 1 || c.inputs[2].rank != 2 ||
                c.inputs[2].dims[1] != c.inputs[0].dims[1] || c.inputs[3].rank != 1 ||
                c.inputs[3].dims[0] != c.inputs[0].dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_shortconv_res@v2: shape mismatch");
            }
            if (c.inputs.size() >= 5u &&
                (c.inputs[4].rank != 2 || c.inputs[4].dims[0] != c.inputs[0].dims[0] || c.inputs[4].dims[1] != c.inputs[0].dims[1])) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_shortconv_res@v2: res shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({TensorDesc::make_dense(DType::FP32, {c.inputs[0].dims[0], c.inputs[0].dims[1]})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_shortconv_norm_clip"; s.since_version = 2;
        s.min_inputs = 4; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w_stat", dtype_bit(DType::FP32), false, false},
            {"state", dtype_bit(DType::FP32), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
            {"dyn_w", dtype_bit(DType::BF16), true, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"dynamic", AttrKind::Bool, false, true, false},
            {"head_dim", AttrKind::I64, false, true, static_cast<int64_t>(128)},
            {"n_heads", AttrKind::I64, false, true, static_cast<int64_t>(8)},
            {"mode", AttrKind::I64, false, true, static_cast<int64_t>(1)},
            {"thresh", AttrKind::F64, false, true, 22.627416997969522},
            {"eps", AttrKind::F64, false, true, 1e-6},
        };
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const bool dyn = c.attrs.get_bool("dynamic", false);
            const int64_t hd = c.attrs.get_i64("head_dim", 128);
            const int64_t nh = c.attrs.get_i64("n_heads", 8);
            if (hd != 128 || nh <= 0 || c.inputs[0].rank != 2 || c.inputs[0].dims[0] < 1 ||
                c.inputs[0].dims[1] != nh * hd || c.inputs[2].rank != 2 ||
                c.inputs[2].dims[1] != c.inputs[0].dims[1] || c.inputs[3].rank != 1 ||
                c.inputs[3].dims[0] != c.inputs[0].dims[0] || (dyn && c.inputs.size() < 5u)) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_shortconv_norm_clip@v2: shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const int64_t nh = c.attrs.get_i64("n_heads", 8);
            out.assign({TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], nh, 128})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_router_bf16"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::FP32), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0], &w = c.inputs[1];
            if (x.rank != 2 || w.rank != 2 || x.dims[0] != 1 || x.dims[1] != w.dims[1] ||
                (x.dims[1] % 4) != 0 || (w.dims[0] % 2) != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_router_bf16@v2: shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({TensorDesc::make_dense(DType::FP32, {1, c.inputs[1].dims[0]})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_moe_i8_w13_silu"; s.since_version = 2;
        s.min_inputs = 5; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"xq", dtype_bit(DType::INT32), false, false},
            {"xs", dtype_bit(DType::FP32), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"w13", dtype_bit(DType::INT8), false, false},
            {"ws13", dtype_bit(DType::FP16), false, false},
        };
        s.outputs = {{"mid", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"gate_softcap", AttrKind::F64, false, true, 4.0},
            {"up_softcap", AttrKind::F64, false, true, 25.0},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& xq = c.inputs[0], &ids = c.inputs[2], &w = c.inputs[3], &ws = c.inputs[4];
            if (xq.rank != 2 || ids.rank != 2 || w.rank != 3 || ws.rank != 2 || (w.dims[1] % 2) != 0 ||
                w.dims[2] != xq.dims[1] * 4 || ws.dims[0] != w.dims[0] || ws.dims[1] != w.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_moe_i8_w13_silu@v2: shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({TensorDesc::make_dense(DType::BF16, {c.inputs[2].dims[0], c.inputs[2].dims[1], c.inputs[3].dims[1] / 2})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_moe_i8_w2_reduce"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"xq", dtype_bit(DType::INT32), false, false},
            {"xs", dtype_bit(DType::FP32), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"topk_weights", dtype_bit(DType::FP32), false, false},
            {"w2", dtype_bit(DType::INT8), false, false},
            {"ws2", dtype_bit(DType::FP16), false, false},
        };
        s.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& xq = c.inputs[0], &ids = c.inputs[2], &wt = c.inputs[3], &w = c.inputs[4], &ws = c.inputs[5];
            if (xq.rank != 3 || ids.rank != 2 || wt.rank != 2 || w.rank != 3 || ws.rank != 2 ||
                w.dims[2] != xq.dims[2] * 4 || ws.dims[0] != w.dims[0] || ws.dims[1] != w.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_moe_i8_w2_reduce@v2: shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({TensorDesc::make_dense(DType::BF16, {c.inputs[2].dims[0], c.inputs[4].dims[1]})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "softcap"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 1; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"cap", AttrKind::F64, false, true, 30.0},
                   {"scale", AttrKind::F64, false, true, 1.0}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            return c.inputs[0].is_valid() ? Status::ok() : Status::error(StatusCode::VerifyFailed, "core.softcap@v2: invalid input");
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({c.inputs[0]});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "cast"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 1; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x", dtype_bit(DType::FP32) | dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"y", dtype_bit(DType::FP32) | dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"dst_dtype", AttrKind::String, true, false, {}}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const std::string_view d = c.attrs.get_string("dst_dtype", "");
            return (d == "bf16" || d == "fp32") ? Status::ok()
                : Status::error(StatusCode::VerifyFailed, "core.cast@v2: dst_dtype must be bf16 or fp32");
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const DType dt = (c.attrs.get_string("dst_dtype", "bf16") == "fp32") ? DType::FP32 : DType::BF16;
            std::vector<int64_t> sh(c.inputs[0].dims.begin(), c.inputs[0].dims.begin() + c.inputs[0].rank);
            out.assign({TensorDesc::make_dense_vec(dt, sh)});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "inkling_rmsnorm_f32"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::FP32), false, false},
            {"w", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            if (c.inputs[0].rank != 2 || c.inputs[1].rank != 1 || c.inputs[1].dims[0] != c.inputs[0].dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.inkling_rmsnorm_f32@v2: shape mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.assign({TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]})});
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    auto verify_moe_i4_w = [](const TensorDesc& w, const TensorDesc& ws, int64_t k_dim, int64_t w_g, const char* tag) -> Status {
        if (w.rank != 3 || ws.rank != 3) {
            return Status::error(StatusCode::VerifyFailed, std::string(tag) + ": expert weights/scales must be rank 3 [E, N, K]");
        }
        if (w.dims[0] <= 0 || w.dims[1] <= 0 || w.dims[2] != k_dim) {
            return Status::error(StatusCode::VerifyFailed, std::string(tag) + ": expert weight shape mismatch");
        }
        if (w_g <= 0 || (k_dim % w_g) != 0 || (w_g != 32 && w_g != 128 && w_g != k_dim)) {
            return Status::error(StatusCode::VerifyFailed, std::string(tag) + ": group_size must be 32, 128, or K");
        }
        if (ws.dims[0] != w.dims[0] || ws.dims[1] != w.dims[1] || ws.dims[2] != (k_dim / w_g)) {
            return Status::error(StatusCode::VerifyFailed, std::string(tag) + ": expert w_scale shape mismatch");
        }
        return Status::ok();
    };

    // Additive v2 op: core.moe_i4_w4a8_gu_silu_q8@v2 computes stacked MoE
    // Gate+Up+SiLU*Mul -> optional RWHT-128 -> A8 quant for INT4 W4A8 experts [E, I, H].
    // Optional inputs sorted_tok_slot [M*K] and expert_offsets [E+1] enable grouped execution.
    OpSchema mguq;
    mguq.domain = "core";
    mguq.name = "moe_i4_w4a8_gu_silu_q8";
    mguq.since_version = 2;
    mguq.min_inputs = 8;
    mguq.max_inputs = 10;
    mguq.min_outputs = 3;
    mguq.max_outputs = 3;
    mguq.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"wg", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsg", dtype_bit(DType::FP16), false, false},
        {"wu", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsu", dtype_bit(DType::FP16), false, false},
        {"sorted_tok_slot", dtype_bit(DType::INT32), true, false},
        {"expert_offsets", dtype_bit(DType::INT32), true, false},
    };
    mguq.outputs = {
        {"ox_q", dtype_bit(DType::INT32), false, false},
        {"ox_scale", dtype_bit(DType::FP32), false, false},
        {"ox_sum", dtype_bit(DType::INT32), false, false},
    };
    mguq.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"out_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"out_act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"out_rot_block", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"out_rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)},
    };
    mguq.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mguq.verify = [verify_moe_i4_w](const OpCallView& c) {
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        const TensorDesc& xsum = c.inputs[2];
        const TensorDesc& ids = c.inputs[3];
        const TensorDesc& wg = c.inputs[4];
        const TensorDesc& wsg = c.inputs[5];
        const TensorDesc& wu = c.inputs[6];
        const TensorDesc& wsu = c.inputs[7];
        if (xq.rank != 2 || xs.rank != 2 || xsum.rank != 2 || ids.rank != 2) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: x/ids must be rank 2");
        }
        const int64_t m = xq.dims[0];
        const int64_t top_k = ids.dims[1];
        const int64_t k_dim = wg.dims[2];
        const int64_t i_dim = wg.dims[1];
        const int64_t e_dim = wg.dims[0];
        if (ids.dims[0] != m || top_k <= 0 || k_dim <= 0 || (k_dim % 128) != 0 || xq.dims[1] != k_dim / 4) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: x/ids/K shape mismatch");
        }
        const int64_t g_w = c.attrs.get_i64("group_size", 32);
        const int64_t raw_ag = c.attrs.get_i64("act_group_size", 128);
        const int64_t eff_ag = (raw_ag <= 0) ? k_dim : raw_ag;
        if (eff_ag <= 0 || (k_dim % eff_ag) != 0 || (eff_ag != 32 && eff_ag != 128 && eff_ag != k_dim)) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: invalid act_group_size");
        }
        if (Status st = verify_moe_i4_w(wg, wsg, k_dim, g_w, "core.moe_i4_w4a8_gu_silu_q8@v2"); !st) return st;
        if (Status st = verify_moe_i4_w(wu, wsu, k_dim, g_w, "core.moe_i4_w4a8_gu_silu_q8@v2"); !st) return st;
        if (!wg.same_shape(wu) || (i_dim % 32) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: gate/up shapes must match and I%32==0");
        }
        const int64_t sum_g = (g_w < eff_ag) ? g_w : eff_ag;
        if (xs.dims[0] != m || xs.dims[1] != k_dim / eff_ag || xsum.dims[0] != m || xsum.dims[1] != k_dim / sum_g) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: x_scale/x_sum shape mismatch");
        }
        if (c.inputs.size() == 9) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: provide both sorted_tok_slot and expert_offsets");
        }
        if (c.inputs.size() == 10) {
            const TensorDesc& sts = c.inputs[8];
            const TensorDesc& eo = c.inputs[9];
            if (sts.rank != 1 || sts.dims[0] != m * top_k || eo.rank != 1 || eo.dims[0] != e_dim + 1) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: sorted_tok_slot/expert_offsets mismatch");
            }
        }
        const int64_t owg = c.attrs.get_i64("out_group_size", 32);
        const int64_t raw_oag = c.attrs.get_i64("out_act_group_size", 128);
        const int64_t oag = (raw_oag <= 0) ? i_dim : raw_oag;
        const int64_t orb = c.attrs.get_i64("out_rot_block", 128);
        if ((oag != 32 && oag != 128) || (orb != 0 && (orb != 128 || (i_dim % 128) != 0))) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: invalid out_act_group_size/out_rot_block");
        }
        const int64_t osg = (owg < oag) ? owg : oag;
        if (osg <= 0 || (i_dim % osg) != 0) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: invalid out_group_size");
        }
        if (!c.explicit_outputs.empty()) {
            const int64_t pairs = m * top_k;
            if (c.explicit_outputs.size() != 3 ||
                !TensorDesc::make_dense(DType::INT32, {pairs, i_dim / 4}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                !TensorDesc::make_dense(DType::FP32, {pairs, i_dim / oag}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                !TensorDesc::make_dense(DType::INT32, {pairs, i_dim / osg}).same_shape_and_dtype(c.explicit_outputs[2])) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_gu_silu_q8@v2: output mismatch");
            }
        }
        return Status::ok();
    };
    mguq.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        const int64_t pairs = c.inputs[3].dims[0] * c.inputs[3].dims[1];
        const int64_t i_dim = c.inputs[4].dims[1];
        const int64_t owg = c.attrs.get_i64("out_group_size", 32);
        const int64_t raw_oag = c.attrs.get_i64("out_act_group_size", 128);
        const int64_t oag = (raw_oag <= 0) ? i_dim : raw_oag;
        const int64_t osg = (owg < oag) ? owg : oag;
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::INT32, {pairs, i_dim / 4}));
        out.push_back(TensorDesc::make_dense(DType::FP32, {pairs, i_dim / oag}));
        out.push_back(TensorDesc::make_dense(DType::INT32, {pairs, i_dim / osg}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mguq)); !st) return st;

    // Additive v2 op: core.moe_i4_w4a8_down@v2 projects per-pair quantized activations
    // [M*K, I/4] through stacked INT4 experts [E, H, I] -> [M, K, H] BF16.
    OpSchema mdown;
    mdown.domain = "core";
    mdown.name = "moe_i4_w4a8_down";
    mdown.since_version = 2;
    mdown.min_inputs = 6;
    mdown.max_inputs = 8;
    mdown.min_outputs = 1;
    mdown.max_outputs = 1;
    mdown.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"wd", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsd", dtype_bit(DType::FP16), false, false},
        {"sorted_tok_slot", dtype_bit(DType::INT32), true, false},
        {"expert_offsets", dtype_bit(DType::INT32), true, false},
    };
    mdown.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    mdown.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"trans_b", AttrKind::Bool, false, true, true},
    };
    mdown.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mdown.verify = [verify_moe_i4_w](const OpCallView& c) {
        if (!c.attrs.get_bool("trans_b", true)) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down@v2: trans_b must be true");
        }
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        const TensorDesc& xsum = c.inputs[2];
        const TensorDesc& ids = c.inputs[3];
        const TensorDesc& wd = c.inputs[4];
        const TensorDesc& wsd = c.inputs[5];
        if (xq.rank != 2 || xs.rank != 2 || xsum.rank != 2 || ids.rank != 2) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down@v2: x/ids must be rank 2");
        }
        const int64_t m = ids.dims[0];
        const int64_t top_k = ids.dims[1];
        const int64_t pairs = m * top_k;
        const int64_t e_dim = wd.dims[0];
        const int64_t h_dim = wd.dims[1];
        const int64_t k_dim = wd.dims[2];
        if (xq.dims[0] != pairs || k_dim <= 0 || (k_dim % 32) != 0 || xq.dims[1] != k_dim / 4) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down@v2: x_q/ids/K shape mismatch");
        }
        const int64_t g_w = c.attrs.get_i64("group_size", 32);
        const int64_t raw_ag = c.attrs.get_i64("act_group_size", 128);
        const int64_t eff_ag = (raw_ag <= 0) ? k_dim : raw_ag;
        if (eff_ag <= 0 || (k_dim % eff_ag) != 0 || (eff_ag != 32 && eff_ag != 128 && eff_ag != k_dim)) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down@v2: invalid act_group_size");
        }
        if (Status st = verify_moe_i4_w(wd, wsd, k_dim, g_w, "core.moe_i4_w4a8_down@v2"); !st) return st;
        const int64_t sum_g = (g_w < eff_ag) ? g_w : eff_ag;
        if (xs.dims[0] != pairs || xs.dims[1] != k_dim / eff_ag || xsum.dims[0] != pairs || xsum.dims[1] != k_dim / sum_g) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down@v2: scale/sum shape mismatch");
        }
        if (c.inputs.size() == 7) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down@v2: provide both sorted_tok_slot and expert_offsets");
        }
        if (c.inputs.size() == 8) {
            const TensorDesc& sts = c.inputs[6];
            const TensorDesc& eo = c.inputs[7];
            if (sts.rank != 1 || sts.dims[0] != pairs || eo.rank != 1 || eo.dims[0] != e_dim + 1) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down@v2: sorted_tok_slot/expert_offsets mismatch");
            }
        }
        if (!c.explicit_outputs.empty() &&
            !TensorDesc::make_dense(DType::BF16, {m, top_k, h_dim}).same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down@v2: output mismatch");
        }
        return Status::ok();
    };
    mdown.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[3].dims[0], c.inputs[3].dims[1], c.inputs[4].dims[1]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mdown)); !st) return st;

    // Additive v2 op: core.moe_weighted_reduce@v2 deterministically reduces
    // y[m, h] = sum_{k=0}^{K-1} weights[m, k] * x[m, k, h] in FP32.
    OpSchema mred;
    mred.domain = "core";
    mred.name = "moe_weighted_reduce";
    mred.since_version = 2;
    mred.min_inputs = 2;
    mred.max_inputs = 2;
    mred.min_outputs = 1;
    mred.max_outputs = 1;
    mred.inputs = {
        {"x", kFloatDTypes, false, false},
        {"weights", dtype_bit(DType::FP32), false, false},
    };
    mred.outputs = {{"y", kFloatDTypes, false, false}};
    mred.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mred.verify = [](const OpCallView& c) {
        const TensorDesc& x = c.inputs[0];
        const TensorDesc& w = c.inputs[1];
        if (x.rank != 3 || w.rank != 2 || x.dims[0] != w.dims[0] || x.dims[1] != w.dims[1]) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_weighted_reduce@v2: x must be [M, K, H] and weights FP32[M, K]");
        }
        if (!c.explicit_outputs.empty() &&
            !TensorDesc::make_dense(x.dtype, {x.dims[0], x.dims[2]}).same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_weighted_reduce@v2: output must be [M, H] matching x dtype");
        }
        return Status::ok();
    };
    mred.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(c.inputs[0].dtype, {c.inputs[0].dims[0], c.inputs[0].dims[2]}));
        return Status::ok();
    };
    // ---- Mixed-precision routed-expert linears (per-projection expert dtypes) ----
    // core.moe_lin_bf16@v2: y[M, top_k, N] = x[m] @ w[expert(p)]^T with BF16 stacked experts [E, N, K].
    // per_slot=false: x is [M, K] (shared activation, p = m*top_k + t).
    // per_slot=true:  x is [M, top_k, K] (per-slot activation, row p).
    {
        OpSchema s;
        s.domain = "core"; s.name = "moe_lin_bf16"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w", dtype_bit(DType::BF16), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"sorted_tok_slot", dtype_bit(DType::INT32), true, false},
            {"expert_offsets", dtype_bit(DType::INT32), true, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"per_slot", AttrKind::Bool, false, true, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& ids = c.inputs[2];
            const bool per_slot = c.attrs.get_bool("per_slot", false);
            if (ids.rank != 2 || ids.dtype != DType::INT32 || ids.dims[0] <= 0 || ids.dims[1] <= 0) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_bf16@v2: topk_ids must be INT32 [M, top_k]");
            }
            if (w.rank != 3 || w.dims[0] <= 0 || w.dims[1] <= 0 || w.dims[2] <= 0 ||
                w.layout != LayoutKind::DenseContiguous) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_bf16@v2: w must be dense BF16 [E, N, K]");
            }
            const int64_t M = ids.dims[0], T = ids.dims[1], E = w.dims[0], N = w.dims[1], K = w.dims[2];
            if (per_slot) {
                if (x.rank != 3 || x.dims[0] != M || x.dims[1] != T || x.dims[2] != K) {
                    return Status::error(StatusCode::VerifyFailed, "core.moe_lin_bf16@v2: per-slot x must be [M, top_k, K]");
                }
            } else if (x.rank != 2 || x.dims[0] != M || x.dims[1] != K) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_bf16@v2: shared x must be [M, K]");
            }
            if (c.inputs.size() == 4) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_bf16@v2: provide both sorted_tok_slot and expert_offsets");
            }
            if (c.inputs.size() == 5) {
                const TensorDesc& sts = c.inputs[3];
                const TensorDesc& eo = c.inputs[4];
                if (sts.rank != 1 || sts.dims[0] != M * T || eo.rank != 1 || eo.dims[0] != E + 1) {
                    return Status::error(StatusCode::VerifyFailed, "core.moe_lin_bf16@v2: sorted_tok_slot/expert_offsets mismatch");
                }
            }
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {M, T, N}).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_bf16@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16,
                {c.inputs[2].dims[0], c.inputs[2].dims[1], c.inputs[1].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "moe_lin_i8_preq"; s.since_version = 2;
        s.min_inputs = 5; s.max_inputs = 7; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x_q", dtype_bit(DType::INT32), false, false},
            {"x_scale", dtype_bit(DType::FP32), false, false},
            {"w", dtype_bit(DType::INT8), false, false},
            {"w_scale", dtype_bit(DType::FP16), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"sorted_tok_slot", dtype_bit(DType::INT32), true, false},
            {"expert_offsets", dtype_bit(DType::INT32), true, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"per_slot", AttrKind::Bool, false, true, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& xq = c.inputs[0];
            const TensorDesc& xs = c.inputs[1];
            const TensorDesc& w = c.inputs[2];
            const TensorDesc& ws = c.inputs[3];
            const TensorDesc& ids = c.inputs[4];
            const bool per_slot = c.attrs.get_bool("per_slot", false);
            if (ids.rank != 2 || ids.dtype != DType::INT32 || ids.dims[0] <= 0 || ids.dims[1] <= 0) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: topk_ids must be INT32 [M, top_k]");
            }
            if (w.rank != 3 || w.dims[0] <= 0 || w.dims[1] <= 0 || w.dims[2] <= 0 ||
                w.layout != LayoutKind::DenseContiguous) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: w must be dense INT8 [E, N, K]");
            }
            const int64_t E = w.dims[0], N = w.dims[1], K = w.dims[2];
            if (K % 128 != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: K must be a multiple of 128");
            }
            if (ws.rank != 2 || ws.dtype != DType::FP16 || ws.layout != LayoutKind::DenseContiguous ||
                ws.dims[0] != E || ws.dims[1] != N) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: w_scale must be dense FP16 [E, N]");
            }
            const int64_t rows = per_slot ? ids.dims[0] * ids.dims[1] : ids.dims[0];
            if (xq.rank != 2 || xq.dims[0] != rows || xq.dims[1] != K / 4) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: x_q must be INT32 [rows, K/4]");
            }
            if (xs.rank != 2 || xs.dtype != DType::FP32 || xs.dims[0] != rows || xs.dims[1] != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: x_scale must be FP32 [rows, 1]");
            }
            if (c.inputs.size() == 6) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: provide both sorted_tok_slot and expert_offsets");
            }
            if (c.inputs.size() == 7) {
                const TensorDesc& sts = c.inputs[5];
                const TensorDesc& eo = c.inputs[6];
                if (sts.rank != 1 || sts.dims[0] != ids.dims[0] * ids.dims[1] || eo.rank != 1 || eo.dims[0] != E + 1) {
                    return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: sorted_tok_slot/expert_offsets mismatch");
                }
            }
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {ids.dims[0], ids.dims[1], N}).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i8_preq@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16,
                {c.inputs[4].dims[0], c.inputs[4].dims[1], c.inputs[2].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "moe_lin_i4_preq"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 8; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x_q", dtype_bit(DType::INT32), false, false},
            {"x_scale", dtype_bit(DType::FP32), false, false},
            {"x_sum", dtype_bit(DType::INT32), false, false},
            {"w", dtype_bit(DType::INT4_SYM_G), false, false},
            {"w_scale", dtype_bit(DType::FP16), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"sorted_tok_slot", dtype_bit(DType::INT32), true, false},
            {"expert_offsets", dtype_bit(DType::INT32), true, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
            {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
            {"per_slot", AttrKind::Bool, false, true, false},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& xq = c.inputs[0];
            const TensorDesc& xs = c.inputs[1];
            const TensorDesc& xsum = c.inputs[2];
            const TensorDesc& w = c.inputs[3];
            const TensorDesc& ws = c.inputs[4];
            const TensorDesc& ids = c.inputs[5];
            const bool per_slot = c.attrs.get_bool("per_slot", false);
            if (ids.rank != 2 || ids.dtype != DType::INT32 || ids.dims[0] <= 0 || ids.dims[1] <= 0) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: topk_ids must be INT32 [M, top_k]");
            }
            if (w.rank != 3 || w.dims[0] <= 0 || w.dims[1] <= 0 || w.dims[2] <= 0 ||
                w.layout != LayoutKind::PackedI4NibbleK) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: w must be packed INT4 [E, N, K]");
            }
            const int64_t E = w.dims[0], N = w.dims[1], K = w.dims[2];
            if (K % 128 != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: K must be a multiple of 128");
            }
            const int64_t w_g = c.attrs.get_i64("group_size", 32);
            if (w_g <= 0 || (K % w_g) != 0 || (w_g != 32 && w_g != 128 && w_g != K)) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: group_size must be 32, 128, or K");
            }
            const int64_t raw_ag = c.attrs.get_i64("act_group_size", 32);
            const int64_t a_g = (raw_ag <= 0) ? K : raw_ag;
            if (a_g <= 0 || (K % a_g) != 0 || (a_g != 32 && a_g != 128 && a_g != K)) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: act_group_size must be 0, 32, 128, or K");
            }
            const int64_t s_g = (w_g < a_g) ? w_g : a_g;
            if (ws.rank != 3 || ws.dtype != DType::FP16 || ws.layout != LayoutKind::DenseContiguous ||
                ws.dims[0] != E || ws.dims[1] != N || ws.dims[2] != K / w_g) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: w_scale must be dense FP16 [E, N, K/group_size]");
            }
            const int64_t rows = per_slot ? ids.dims[0] * ids.dims[1] : ids.dims[0];
            if (xq.rank != 2 || xq.dims[0] != rows || xq.dims[1] != K / 4) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: x_q must be INT32 [rows, K/4]");
            }
            if (xs.rank != 2 || xs.dtype != DType::FP32 || xs.dims[0] != rows || xs.dims[1] != K / a_g) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: x_scale must be FP32 [rows, K/act_group_size]");
            }
            if (xsum.rank != 2 || xsum.dims[0] != rows || xsum.dims[1] != K / s_g) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: x_sum must be INT32 [rows, K/min(group_size, act_group_size)]");
            }
            if (c.inputs.size() == 7) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: provide both sorted_tok_slot and expert_offsets");
            }
            if (c.inputs.size() == 8) {
                const TensorDesc& sts = c.inputs[6];
                const TensorDesc& eo = c.inputs[7];
                if (sts.rank != 1 || sts.dims[0] != ids.dims[0] * ids.dims[1] || eo.rank != 1 || eo.dims[0] != E + 1) {
                    return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: sorted_tok_slot/expert_offsets mismatch");
                }
            }
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {ids.dims[0], ids.dims[1], N}).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_lin_i4_preq@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16,
                {c.inputs[5].dims[0], c.inputs[5].dims[1], c.inputs[3].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    // ---- Generic mixed-precision stream ops + CCA/SDPA/router/MoE ops ----
    {
        OpSchema s;
        s.domain = "core"; s.name = "rmsnorm_mixed"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x", dtype_bit(DType::FP32), false, false},
                    {"weight", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0]; const TensorDesc& w = c.inputs[1];
            if (x.rank != 2 || w.rank != 1 || x.dims[1] != w.dims[0] || x.dims[0] <= 0 || x.dims[1] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed@v2: x FP32[M,H], weight BF16[H] required");
            if (c.attrs.get_f64("eps", 1e-6) <= 0.0)
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed@v2: eps must be > 0");
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {x.dims[0], x.dims[1]}).same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // Additive v2 op: core.rmsnorm_mixed_quant_a8@v2 fuses FP32-stream RMSNorm
        // (BF16-rounded semantics) with optional RWHT-128 and per-token INT8 quant.
        OpSchema s;
        s.domain = "core";
        s.name = "rmsnorm_mixed_quant_a8";
        s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 2; s.max_outputs = 2;
        s.inputs = {{"x", dtype_bit(DType::FP32), false, false},
                    {"weight", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"x_q", dtype_bit(DType::INT32), false, false},
                     {"x_scale", dtype_bit(DType::FP32), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6},
                   {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
                   {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            if (x.rank != 2 || w.rank != 1 || x.dims[1] != w.dims[0] || x.dims[0] <= 0 || x.dims[1] <= 0 ||
                (x.dims[1] % 128) != 0 || x.dims[1] > 6144) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed_quant_a8@v2: x FP32[M,H<=6144, H%128==0], weight BF16[H] required");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 0);
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed_quant_a8@v2: rot_block must be 0 or 128");
            }
            if (c.attrs.get_f64("eps", 1e-6) <= 0.0) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed_quant_a8@v2: eps must be > 0");
            }
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 2 ||
                    !TensorDesc::make_dense(DType::INT32, {x.dims[0], x.dims[1] / 4}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::FP32, {x.dims[0], 1}).same_shape_and_dtype(c.explicit_outputs[1])) {
                    return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed_quant_a8@v2: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& x = c.inputs[0];
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::INT32, {x.dims[0], x.dims[1] / 4}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {x.dims[0], 1}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // Additive v2 op: core.rmsnorm_mixed_quant_a8_out@v2 also writes the normalized
        // BF16 stream (used by downstream consumers such as Zaya's router) alongside
        // the pre-quantized A8 input for fused projections.
        OpSchema s;
        s.domain = "core";
        s.name = "rmsnorm_mixed_quant_a8_out";
        s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 3; s.max_outputs = 3;
        s.inputs = {{"x", dtype_bit(DType::FP32), false, false},
                    {"weight", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false},
                     {"x_q", dtype_bit(DType::INT32), false, false},
                     {"x_scale", dtype_bit(DType::FP32), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6},
                   {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
                   {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            if (x.rank != 2 || w.rank != 1 || x.dims[1] != w.dims[0] || x.dims[0] <= 0 || x.dims[1] <= 0 ||
                (x.dims[1] % 128) != 0 || x.dims[1] > 6144) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed_quant_a8_out@v2: x FP32[M,H<=6144, H%128==0], weight BF16[H] required");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 0);
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed_quant_a8_out@v2: rot_block must be 0 or 128");
            }
            if (c.attrs.get_f64("eps", 1e-6) <= 0.0) {
                return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed_quant_a8_out@v2: eps must be > 0");
            }
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 3 ||
                    !TensorDesc::make_dense(DType::BF16, {x.dims[0], x.dims[1]}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::INT32, {x.dims[0], x.dims[1] / 4}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::FP32, {x.dims[0], 1}).same_shape_and_dtype(c.explicit_outputs[2])) {
                    return Status::error(StatusCode::VerifyFailed, "core.rmsnorm_mixed_quant_a8_out@v2: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& x = c.inputs[0];
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {x.dims[0], x.dims[1]}));
            out.push_back(TensorDesc::make_dense(DType::INT32, {x.dims[0], x.dims[1] / 4}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {x.dims[0], 1}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "affine_scale"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x", dtype_bit(DType::BF16), false, false},
                    {"scale", dtype_bit(DType::BF16), false, false},
                    {"bias", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"y", dtype_bit(DType::FP32), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            if (x.rank < 2) return Status::error(StatusCode::VerifyFailed, "core.affine_scale@v2: x rank>=2 required");
            const int64_t H = x.dims[x.rank - 1];
            if (c.inputs[1].rank != 1 || c.inputs[2].rank != 1 || c.inputs[1].dims[0] != H || c.inputs[2].dims[0] != H)
                return Status::error(StatusCode::VerifyFailed, "core.affine_scale@v2: scale/bias [H] required");
            if (!c.explicit_outputs.empty()) {
                std::vector<int64_t> sh;
                for (uint32_t i = 0; i < x.rank; ++i) sh.push_back(x.dims[i]);
                if (!TensorDesc::make_dense_vec(DType::FP32, sh).same_shape_and_dtype(c.explicit_outputs[0]))
                    return Status::error(StatusCode::VerifyFailed, "core.affine_scale@v2: output must be FP32 same shape");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& x = c.inputs[0];
            std::vector<int64_t> sh(x.dims.begin(), x.dims.begin() + x.rank);
            out.clear(); out.push_back(TensorDesc::make_dense_vec(DType::FP32, sh));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "residual_merge"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"hidden", dtype_bit(DType::BF16), false, false},
                    {"hidden_scale", dtype_bit(DType::BF16), false, false},
                    {"hidden_bias", dtype_bit(DType::BF16), false, false},
                    {"residual", dtype_bit(DType::FP32), false, false},
                    {"residual_scale", dtype_bit(DType::BF16), false, false},
                    {"residual_bias", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"y", kFloatDTypes, false, false}};
        s.attrs = {{"out_dtype", AttrKind::String, false, true, std::string("fp32")}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& h = c.inputs[0]; const TensorDesc& r = c.inputs[3];
            if (h.rank != 2 || r.rank != 2 || h.dims[0] != r.dims[0] || h.dims[1] != r.dims[1])
                return Status::error(StatusCode::VerifyFailed, "core.residual_merge@v2: hidden BF16 and residual FP32 same [M,H] required");
            const int64_t H = h.dims[1];
            for (int i : {1, 2, 4, 5}) {
                if (c.inputs[i].rank != 1 || c.inputs[i].dims[0] != H)
                    return Status::error(StatusCode::VerifyFailed, "core.residual_merge@v2: per-channel params [H] required");
            }
            const std::string_view od = c.attrs.get_string("out_dtype", "fp32");
            if (od != "fp32" && od != "bf16")
                return Status::error(StatusCode::VerifyFailed, "core.residual_merge@v2: out_dtype must be fp32 or bf16");
            if (!c.explicit_outputs.empty()) {
                const DType dt = (od == "bf16") ? DType::BF16 : DType::FP32;
                if (!TensorDesc::make_dense(dt, {h.dims[0], H}).same_shape_and_dtype(c.explicit_outputs[0]))
                    return Status::error(StatusCode::VerifyFailed, "core.residual_merge@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const std::string_view od = c.attrs.get_string("out_dtype", "fp32");
            const DType dt = (od == "bf16") ? DType::BF16 : DType::FP32;
            out.clear(); out.push_back(TensorDesc::make_dense(dt, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // Additive v2 op: fused residual_merge + RMSNorm-mixed + A8 quant.
        OpSchema s;
        s.domain = "core"; s.name = "residual_rmsnorm_quant_a8"; s.since_version = 2;
        s.min_inputs = 7; s.max_inputs = 7; s.min_outputs = 3; s.max_outputs = 3;
        s.inputs = {{"hidden", dtype_bit(DType::BF16), false, false},
                    {"hidden_scale", dtype_bit(DType::BF16), false, false},
                    {"hidden_bias", dtype_bit(DType::BF16), false, false},
                    {"residual", dtype_bit(DType::FP32), false, false},
                    {"residual_scale", dtype_bit(DType::BF16), false, false},
                    {"residual_bias", dtype_bit(DType::BF16), false, false},
                    {"norm_weight", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"residual_out", dtype_bit(DType::FP32), false, false},
                     {"x_q", dtype_bit(DType::INT32), false, false},
                     {"x_scale", dtype_bit(DType::FP32), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6},
                   {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
                   {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& h = c.inputs[0]; const TensorDesc& r = c.inputs[3]; const TensorDesc& w = c.inputs[6];
            if (h.rank != 2 || r.rank != 2 || w.rank != 1 || h.dims[0] != r.dims[0] || h.dims[1] != r.dims[1] ||
                h.dims[1] != w.dims[0] || h.dims[0] <= 0 || h.dims[1] <= 0 || (h.dims[1] % 128) != 0 || h.dims[1] > 6144)
                return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8@v2: shape mismatch");
            const int64_t H = h.dims[1];
            for (int i : {1, 2, 4, 5}) {
                if (c.inputs[i].rank != 1 || c.inputs[i].dims[0] != H)
                    return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8@v2: per-channel params [H] required");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 0);
            if (rb != 0 && rb != 128)
                return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8@v2: rot_block must be 0 or 128");
            if (c.attrs.get_f64("eps", 1e-6) <= 0.0)
                return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8@v2: eps must be > 0");
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 3 ||
                    !TensorDesc::make_dense(DType::FP32, {h.dims[0], H}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::INT32, {h.dims[0], H / 4}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::FP32, {h.dims[0], 1}).same_shape_and_dtype(c.explicit_outputs[2]))
                    return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& h = c.inputs[0];
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::FP32, {h.dims[0], h.dims[1]}));
            out.push_back(TensorDesc::make_dense(DType::INT32, {h.dims[0], h.dims[1] / 4}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {h.dims[0], 1}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // Additive v2 op: fused residual_merge + RMSNorm-mixed + A8 quant + BF16 normalized stream.
        OpSchema s;
        s.domain = "core"; s.name = "residual_rmsnorm_quant_a8_out"; s.since_version = 2;
        s.min_inputs = 7; s.max_inputs = 7; s.min_outputs = 4; s.max_outputs = 4;
        s.inputs = {{"hidden", dtype_bit(DType::BF16), false, false},
                    {"hidden_scale", dtype_bit(DType::BF16), false, false},
                    {"hidden_bias", dtype_bit(DType::BF16), false, false},
                    {"residual", dtype_bit(DType::FP32), false, false},
                    {"residual_scale", dtype_bit(DType::BF16), false, false},
                    {"residual_bias", dtype_bit(DType::BF16), false, false},
                    {"norm_weight", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"residual_out", dtype_bit(DType::FP32), false, false},
                     {"y", dtype_bit(DType::BF16), false, false},
                     {"x_q", dtype_bit(DType::INT32), false, false},
                     {"x_scale", dtype_bit(DType::FP32), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6},
                   {"rot_block", AttrKind::I64, false, true, static_cast<int64_t>(0)},
                   {"rot_seed", AttrKind::I64, false, true, static_cast<int64_t>(1337)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& h = c.inputs[0]; const TensorDesc& r = c.inputs[3]; const TensorDesc& w = c.inputs[6];
            if (h.rank != 2 || r.rank != 2 || w.rank != 1 || h.dims[0] != r.dims[0] || h.dims[1] != r.dims[1] ||
                h.dims[1] != w.dims[0] || h.dims[0] <= 0 || h.dims[1] <= 0 || (h.dims[1] % 128) != 0 || h.dims[1] > 6144)
                return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8_out@v2: shape mismatch");
            const int64_t H = h.dims[1];
            for (int i : {1, 2, 4, 5}) {
                if (c.inputs[i].rank != 1 || c.inputs[i].dims[0] != H)
                    return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8_out@v2: per-channel params [H] required");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 0);
            if (rb != 0 && rb != 128)
                return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8_out@v2: rot_block must be 0 or 128");
            if (c.attrs.get_f64("eps", 1e-6) <= 0.0)
                return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8_out@v2: eps must be > 0");
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 4 ||
                    !TensorDesc::make_dense(DType::FP32, {h.dims[0], H}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::BF16, {h.dims[0], H}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::INT32, {h.dims[0], H / 4}).same_shape_and_dtype(c.explicit_outputs[2]) ||
                    !TensorDesc::make_dense(DType::FP32, {h.dims[0], 1}).same_shape_and_dtype(c.explicit_outputs[3]))
                    return Status::error(StatusCode::VerifyFailed, "core.residual_rmsnorm_quant_a8_out@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& h = c.inputs[0];
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::FP32, {h.dims[0], h.dims[1]}));
            out.push_back(TensorDesc::make_dense(DType::BF16, {h.dims[0], h.dims[1]}));
            out.push_back(TensorDesc::make_dense(DType::INT32, {h.dims[0], h.dims[1] / 4}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {h.dims[0], 1}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "cca_mix"; s.since_version = 2;
        s.min_inputs = 14; s.max_inputs = 14; s.min_outputs = 3; s.max_outputs = 3;
        s.inputs = {{"q_raw", dtype_bit(DType::BF16), false, false},
                    {"k_raw", dtype_bit(DType::BF16), false, false},
                    {"v_cur", dtype_bit(DType::BF16), false, false},
                    {"v_del", dtype_bit(DType::BF16), false, false},
                    {"depth_w", dtype_bit(DType::BF16), false, false},
                    {"depth_b", dtype_bit(DType::BF16), false, false},
                    {"group_w", dtype_bit(DType::BF16), false, false},
                    {"group_b", dtype_bit(DType::BF16), false, false},
                    {"temp", dtype_bit(DType::BF16), false, false},
                    {"cos", dtype_bit(DType::BF16), false, false},
                    {"sin", dtype_bit(DType::BF16), false, false},
                    {"pos", dtype_bit(DType::INT32), false, false},
                    {"state_conv", dtype_bit(DType::BF16), false, false},
                    {"state_v", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"q_out", dtype_bit(DType::BF16), false, false},
                     {"k_out", dtype_bit(DType::BF16), false, false},
                     {"v_out", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.attrs = {{"verify_rows", AttrKind::I64, false, true, static_cast<int64_t>(0)},
                   {"canvas_rows", AttrKind::I64, false, true, static_cast<int64_t>(0)}};
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0]; const TensorDesc& k = c.inputs[1];
            const TensorDesc& vc = c.inputs[2]; const TensorDesc& vd = c.inputs[3];
            if (q.rank != 3 || k.rank != 3 || vc.rank != 2 || vd.rank != 2)
                return Status::error(StatusCode::VerifyFailed, "core.cca_mix@v2: invalid ranks");
            const int64_t M = q.dims[0], HQ = q.dims[1], HKV = k.dims[1], D = q.dims[2];
            if (M <= 0 || HQ <= 0 || HKV <= 0 || D != 128 || k.dims[0] != M || k.dims[2] != D ||
                vc.dims[0] != M || vd.dims[0] != M || vc.dims[1] != vd.dims[1] || vc.dims[1] != HKV * D / 2)
                return Status::error(StatusCode::VerifyFailed, "core.cca_mix@v2: q/k/v shape mismatch");
            const int64_t C = (HQ + HKV) * D;
            if (c.inputs[4].rank != 3 || c.inputs[4].dims[0] != C || c.inputs[4].dims[1] != 1 || c.inputs[4].dims[2] != 2 ||
                c.inputs[5].rank != 1 || c.inputs[5].dims[0] != C ||
                c.inputs[6].rank != 3 || c.inputs[6].dims[0] != C || c.inputs[6].dims[1] != D || c.inputs[6].dims[2] != 2 ||
                c.inputs[7].rank != 1 || c.inputs[7].dims[0] != C ||
                c.inputs[8].rank != 1 || c.inputs[8].dims[0] != HKV)
                return Status::error(StatusCode::VerifyFailed, "core.cca_mix@v2: conv/temp weight shape mismatch");
            if (c.inputs[9].rank != 2 || c.inputs[10].rank != 2 ||
                !c.inputs[9].same_shape_and_dtype(c.inputs[10]) || c.inputs[9].dims[0] <= 0 || c.inputs[9].dims[1] <= 0 ||
                (c.inputs[9].dims[1] % 2) != 0 || c.inputs[9].dims[1] > D)
                return Status::error(StatusCode::VerifyFailed, "core.cca_mix@v2: cos/sin shape mismatch");
            if (c.inputs[11].rank != 1 || c.inputs[11].dims[0] != M ||
                c.inputs[12].rank != 2 || c.inputs[12].dims[0] < 2 || c.inputs[12].dims[1] != C ||
                c.inputs[13].rank != 2 || c.inputs[13].dims[0] < 2 || c.inputs[13].dims[1] != vc.dims[1])
                return Status::error(StatusCode::VerifyFailed, "core.cca_mix@v2: pos/state shape mismatch");
            const int64_t vr = c.attrs.get_i64("verify_rows", 0);
            const int64_t cr = c.attrs.get_i64("canvas_rows", 0);
            if (cr > 0 && (vr <= 0 || M != vr + cr)) {
                return Status::error(StatusCode::VerifyFailed, "core.cca_mix@v2: verify_rows + canvas_rows must equal M");
            }
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 3 ||
                    !c.explicit_outputs[0].same_shape_and_dtype(q) ||
                    !c.explicit_outputs[1].same_shape_and_dtype(k) ||
                    !c.explicit_outputs[2].same_shape_and_dtype(TensorDesc::make_dense(DType::BF16, {M, HKV, D})))
                    return Status::error(StatusCode::VerifyFailed, "core.cca_mix@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(c.inputs[0]);
            out.push_back(c.inputs[1]);
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[1].dims[1], c.inputs[0].dims[2]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "cca_state"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 0; s.max_outputs = 0;
        s.inputs = {{"q_raw", dtype_bit(DType::BF16), false, false},
                    {"k_raw", dtype_bit(DType::BF16), false, false},
                    {"v_del", dtype_bit(DType::BF16), false, false},
                    {"pos", dtype_bit(DType::INT32), false, false},
                    {"state_conv", dtype_bit(DType::BF16), false, true},
                    {"state_v", dtype_bit(DType::BF16), false, true}};
        s.attrs = {{"write_rows", AttrKind::I64, false, true, static_cast<int64_t>(0)}};
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0]; const TensorDesc& k = c.inputs[1];
            const TensorDesc& vd = c.inputs[2];
            if (q.rank != 3 || k.rank != 3 || vd.rank != 2) return Status::error(StatusCode::VerifyFailed, "core.cca_state@v2: invalid ranks");
            const int64_t M = q.dims[0], HQ = q.dims[1], HKV = k.dims[1], D = q.dims[2];
            if (D != 128 || k.dims[0] != M || k.dims[2] != D || vd.dims[0] != M || vd.dims[1] != HKV * D / 2 ||
                c.inputs[3].rank != 1 || c.inputs[3].dims[0] != M)
                return Status::error(StatusCode::VerifyFailed, "core.cca_state@v2: shape mismatch");
            const int64_t C = (HQ + HKV) * D;
            if (c.inputs[4].rank != 2 || c.inputs[4].dims[0] < 2 || c.inputs[4].dims[1] != C ||
                c.inputs[5].rank != 2 || c.inputs[5].dims[0] < 2 || c.inputs[5].dims[1] != vd.dims[1])
                return Status::error(StatusCode::VerifyFailed, "core.cca_state@v2: state shape mismatch");
            const int64_t wr = c.attrs.get_i64("write_rows", 0);
            if (wr < 0 || wr > M) return Status::error(StatusCode::VerifyFailed, "core.cca_state@v2: write_rows out of range");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView&, std::vector<TensorDesc>& out) { out.clear(); return Status::ok(); };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "sdpa_kv"; s.since_version = 2;
        s.min_inputs = 4; s.max_inputs = 4; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"q", dtype_bit(DType::BF16), false, false},
                    {"k_cache", dtype_bit(DType::BF16), false, false},
                    {"v_cache", dtype_bit(DType::BF16), false, false},
                    {"seq_len", dtype_bit(DType::INT32), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"scale", AttrKind::F64, false, true, 0.0},
                   {"causal", AttrKind::Bool, false, true, true},
                   {"sliding_window", AttrKind::I64, false, true, static_cast<int64_t>(0)},
                   {"tiled", AttrKind::Bool, false, true, true},
                   {"ring", AttrKind::Bool, false, true, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& k = c.inputs[1]; const TensorDesc& v = c.inputs[2];
            if (q.rank != 3 || k.rank != 3 || v.rank != 3 ||
                (q.dims[2] != 64 && q.dims[2] != 128) || !k.same_shape(v) ||
                k.dims[2] != q.dims[2] || (q.dims[1] % k.dims[1]) != 0 || q.dims[0] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv@v2: q[M,HQ,64|128], k/v[KV,HKV,64|128] required");
            if (c.inputs[3].dtype != DType::INT32 || c.inputs[3].rank != 1 || c.inputs[3].dims[0] != 1)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv@v2: seq_len INT32[1] required");
            if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // Tree-verify GQA attention: per-row tree depth (RoPE position offset) and ancestor mask.
        OpSchema s;
        s.domain = "core"; s.name = "sdpa_kv_tree"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"q", dtype_bit(DType::BF16), false, false},
                    {"k_cache", dtype_bit(DType::BF16), false, false},
                    {"v_cache", dtype_bit(DType::BF16), false, false},
                    {"seq_len", dtype_bit(DType::INT32), false, false},
                    {"tree_depth", dtype_bit(DType::INT32), false, false},
                    {"tree_anc", dtype_bit(DType::INT32), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"scale", AttrKind::F64, false, true, 0.0},
                   {"sliding_window", AttrKind::I64, false, true, static_cast<int64_t>(0)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& k = c.inputs[1];
            const TensorDesc& v = c.inputs[2];
            if (q.rank != 3 || k.rank != 3 || v.rank != 3 || q.dims[2] != 128 || !k.same_shape(v) ||
                k.dims[2] != 128 || (q.dims[1] % k.dims[1]) != 0 || q.dims[0] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_tree@v2: q[M,HQ,128], k/v[KV,HKV,128] required");
            if (c.inputs[3].dtype != DType::INT32 || c.inputs[3].rank != 1 || c.inputs[3].dims[0] != 1)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_tree@v2: seq_len INT32[1] required");
            for (int i = 4; i <= 5; ++i) {
                if (c.inputs[i].dtype != DType::INT32 || c.inputs[i].rank != 1 || c.inputs[i].dims[0] != q.dims[0])
                    return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_tree@v2: tree metadata INT32[M] required");
            }
            if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_tree@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "sdpa_kv_sf"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"q", dtype_bit(DType::BF16), false, false},
                    {"k_cur", dtype_bit(DType::BF16), false, false},
                    {"v_cur", dtype_bit(DType::BF16), false, false},
                    {"k_cache", dtype_bit(DType::BF16), false, false},
                    {"v_cache", dtype_bit(DType::BF16), false, false},
                    {"seq_len", dtype_bit(DType::INT32), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"scale", AttrKind::F64, false, true, 0.0},
                   {"verify_rows", AttrKind::I64, false, true, static_cast<int64_t>(8)},
                   {"canvas_rows", AttrKind::I64, false, true, static_cast<int64_t>(16)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& kc = c.inputs[1]; const TensorDesc& vc = c.inputs[2];
            const TensorDesc& kcache = c.inputs[3]; const TensorDesc& vcache = c.inputs[4];
            if (q.rank != 3 || kc.rank != 3 || vc.rank != 3 || kcache.rank != 3 || vcache.rank != 3 ||
                q.dims[2] != 128 || kc.dims[0] != q.dims[0] || kc.dims[2] != 128 ||
                !kc.same_shape(vc) || !kcache.same_shape(vcache) ||
                kcache.dims[1] != kc.dims[1] || kcache.dims[2] != 128 ||
                (q.dims[1] % kc.dims[1]) != 0 || q.dims[0] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_sf@v2: bad q/k/v/cache shapes");
            if (c.inputs[5].dtype != DType::INT32 || c.inputs[5].rank != 1 || c.inputs[5].dims[0] != 1)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_sf@v2: seq_len INT32[1] required");
            const int64_t vr = c.attrs.get_i64("verify_rows", 8);
            const int64_t cr = c.attrs.get_i64("canvas_rows", 16);
            if (vr <= 0 || cr < 0 || q.dims[0] != vr + cr)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_sf@v2: rows must equal verify_rows + canvas_rows");
            if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_sf@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "sdpa_kv_sf_i8"; s.since_version = 2;
        s.min_inputs = 8; s.max_inputs = 8; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"q", dtype_bit(DType::BF16), false, false},
                    {"k_cur", dtype_bit(DType::BF16), false, false},
                    {"v_cur", dtype_bit(DType::BF16), false, false},
                    {"k_cache", dtype_bit(DType::INT8), false, false},
                    {"v_cache", dtype_bit(DType::INT8), false, false},
                    {"k_scale", dtype_bit(DType::FP16), false, false},
                    {"v_scale", dtype_bit(DType::FP16), false, false},
                    {"seq_len", dtype_bit(DType::INT32), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"scale", AttrKind::F64, false, true, 0.0},
                   {"verify_rows", AttrKind::I64, false, true, static_cast<int64_t>(8)},
                   {"canvas_rows", AttrKind::I64, false, true, static_cast<int64_t>(16)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& kc = c.inputs[1]; const TensorDesc& vc = c.inputs[2];
            const TensorDesc& kcache = c.inputs[3]; const TensorDesc& vcache = c.inputs[4];
            const TensorDesc& ks = c.inputs[5]; const TensorDesc& vs = c.inputs[6];
            if (q.rank != 3 || kc.rank != 3 || vc.rank != 3 || kcache.rank != 3 || vcache.rank != 3 ||
                ks.rank != 3 || vs.rank != 3 ||
                q.dims[2] != 128 || kc.dims[0] != q.dims[0] || kc.dims[2] != 128 ||
                !kc.same_shape(vc) || !kcache.same_shape(vcache) || !ks.same_shape(vs) ||
                kcache.dims[1] != kc.dims[1] || kcache.dims[2] != 128 ||
                ks.dims[0] != kcache.dims[0] || ks.dims[1] != kcache.dims[1] || ks.dims[2] != 4 ||
                (q.dims[1] % kc.dims[1]) != 0 || q.dims[0] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_sf_i8@v2: bad q/k/v/cache/scale shapes");
            if (c.inputs[7].dtype != DType::INT32 || c.inputs[7].rank != 1 || c.inputs[7].dims[0] != 1)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_sf_i8@v2: seq_len INT32[1] required");
            const int64_t vr = c.attrs.get_i64("verify_rows", 8);
            const int64_t cr = c.attrs.get_i64("canvas_rows", 16);
            if (vr <= 0 || cr < 0 || q.dims[0] != vr + cr)
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_sf_i8@v2: rows must equal verify_rows + canvas_rows");
            if (!c.explicit_outputs.empty() && !q.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.sdpa_kv_sf_i8@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "zaya_router"; s.since_version = 2;
        s.min_inputs = 10; s.max_inputs = 12; s.min_outputs = 3; s.max_outputs = 3;
        s.inputs = {{"hidden", dtype_bit(DType::BF16), false, false},
                    {"down_w", dtype_bit(DType::BF16), false, false},
                    {"down_b", dtype_bit(DType::BF16), false, false},
                    {"norm_w", dtype_bit(DType::BF16), false, false},
                    {"fc1_w", dtype_bit(DType::BF16), false, false},
                    {"fc1_b", dtype_bit(DType::BF16), false, false},
                    {"fc2_w", dtype_bit(DType::BF16), false, false},
                    {"fc2_b", dtype_bit(DType::BF16), false, false},
                    {"out_w", dtype_bit(DType::BF16), false, false},
                    {"balancing_bias", dtype_bit(DType::FP32), false, false},
                    {"prev_router", dtype_bit(DType::BF16), true, false},
                    {"router_scale", dtype_bit(DType::BF16), true, false}};
        s.outputs = {{"expert_idx", dtype_bit(DType::INT32), false, false},
                     {"expert_weight", dtype_bit(DType::FP32), false, false},
                     {"router_hidden", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"use_eda", AttrKind::Bool, false, true, false},
                   {"skip_id", AttrKind::I64, false, true, static_cast<int64_t>(16)},
                   {"eps", AttrKind::F64, false, true, 1e-5}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& h = c.inputs[0]; const TensorDesc& dw = c.inputs[1];
            if (h.rank != 2 || dw.rank != 2 || h.dims[1] != dw.dims[1]) return Status::error(StatusCode::VerifyFailed, "core.zaya_router@v2: hidden/down_w shape mismatch");
            const int64_t M = h.dims[0], R = dw.dims[0];
            if (R != 256) return Status::error(StatusCode::VerifyFailed, "core.zaya_router@v2: router_hidden_size must be 256");
            const TensorDesc& db = c.inputs[2]; const TensorDesc& nw = c.inputs[3];
            const TensorDesc& f1w = c.inputs[4]; const TensorDesc& f1b = c.inputs[5];
            const TensorDesc& f2w = c.inputs[6]; const TensorDesc& f2b = c.inputs[7];
            const TensorDesc& ow = c.inputs[8]; const TensorDesc& bal = c.inputs[9];
            if (db.rank != 1 || db.dims[0] != R || nw.rank != 1 || nw.dims[0] != R ||
                f1w.rank != 2 || f1w.dims[0] != R || f1w.dims[1] != R || f1b.rank != 1 || f1b.dims[0] != R ||
                f2w.rank != 2 || f2w.dims[0] != R || f2w.dims[1] != R || f2b.rank != 1 || f2b.dims[0] != R ||
                ow.rank != 2 || ow.dims[1] != R || bal.rank != 1 || bal.dims[0] != ow.dims[0])
                return Status::error(StatusCode::VerifyFailed, "core.zaya_router@v2: router weights shape mismatch");
            if (c.inputs.size() > 10 && (c.inputs[10].rank != 2 || c.inputs[10].dims[0] != M || c.inputs[10].dims[1] != R))
                return Status::error(StatusCode::VerifyFailed, "core.zaya_router@v2: prev_router must be [M,R]");
            if (c.inputs.size() > 11 && (c.inputs[11].rank != 1 || c.inputs[11].dims[0] != R))
                return Status::error(StatusCode::VerifyFailed, "core.zaya_router@v2: router_scale must be [R]");
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 3 ||
                    !TensorDesc::make_dense(DType::INT32, {M}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::FP32, {M}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::BF16, {M, R}).same_shape_and_dtype(c.explicit_outputs[2]))
                    return Status::error(StatusCode::VerifyFailed, "core.zaya_router@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const int64_t M = c.inputs[0].dims[0], R = c.inputs[1].dims[0];
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::INT32, {M}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {M}));
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, R}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    auto reg_moe_op = [&](const char* name, bool gu, bool i8) -> Status {
        OpSchema s;
        s.domain = "core"; s.name = name; s.since_version = 2;
        s.min_inputs = i8 ? (gu ? 4u : 5u) : (gu ? 3u : 4u);
        s.max_inputs = s.min_inputs; s.min_outputs = 1; s.max_outputs = 1;
        if (gu) {
            if (i8) {
                s.inputs = {{"hidden", dtype_bit(DType::BF16), false, false},
                            {"w", dtype_bit(DType::INT8), false, false},
                            {"w_scale", dtype_bit(DType::FP16), false, false},
                            {"idx", dtype_bit(DType::INT32), false, false}};
            } else {
                s.inputs = {{"hidden", dtype_bit(DType::BF16), false, false},
                            {"w", dtype_bit(DType::BF16), false, false},
                            {"idx", dtype_bit(DType::INT32), false, false}};
            }
        } else {
            if (i8) {
                s.inputs = {{"act", dtype_bit(DType::BF16), false, false},
                            {"w", dtype_bit(DType::INT8), false, false},
                            {"w_scale", dtype_bit(DType::FP16), false, false},
                            {"idx", dtype_bit(DType::INT32), false, false},
                            {"weight", dtype_bit(DType::FP32), false, false}};
            } else {
                s.inputs = {{"act", dtype_bit(DType::BF16), false, false},
                            {"w", dtype_bit(DType::BF16), false, false},
                            {"idx", dtype_bit(DType::INT32), false, false},
                            {"weight", dtype_bit(DType::FP32), false, false}};
            }
        }
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [gu, i8](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const size_t idx_i = i8 ? 3 : 2;
            if (w.rank != 3) return Status::error(StatusCode::VerifyFailed, "moe gu/down: w must be 3D");
            if (gu) {
                const int64_t E = w.dims[0], I2 = w.dims[1], H = w.dims[2];
                if (x.rank != 2 || x.dims[1] != H || (I2 % 2) != 0) return Status::error(StatusCode::VerifyFailed, "moe_gu: shape mismatch");
                const int64_t I = I2 / 2;
                if (c.inputs[idx_i].dtype != DType::INT32 || c.inputs[idx_i].rank != 1 || c.inputs[idx_i].dims[0] != x.dims[0])
                    return Status::error(StatusCode::VerifyFailed, "moe_gu: idx mismatch");
                if (i8 && (c.inputs[2].dtype != DType::FP16 || c.inputs[2].rank != 2 || c.inputs[2].dims[0] != E || c.inputs[2].dims[1] != I2))
                    return Status::error(StatusCode::VerifyFailed, "moe_gu_i8: w_scale mismatch");
                if (!c.explicit_outputs.empty() && !TensorDesc::make_dense(DType::BF16, {x.dims[0], I}).same_shape_and_dtype(c.explicit_outputs[0]))
                    return Status::error(StatusCode::VerifyFailed, "moe_gu: output mismatch");
            } else {
                const int64_t E = w.dims[0], H = w.dims[1], I = w.dims[2];
                if (x.rank != 2 || x.dims[1] != I) return Status::error(StatusCode::VerifyFailed, "moe_down: shape mismatch");
                if (c.inputs[idx_i].dtype != DType::INT32 || c.inputs[idx_i].rank != 1 || c.inputs[idx_i].dims[0] != x.dims[0])
                    return Status::error(StatusCode::VerifyFailed, "moe_down: idx mismatch");
                const size_t wt_i = i8 ? 4 : 3;
                if (c.inputs[wt_i].dtype != DType::FP32 || c.inputs[wt_i].rank != 1 || c.inputs[wt_i].dims[0] != x.dims[0])
                    return Status::error(StatusCode::VerifyFailed, "moe_down: weight mismatch");
                if (i8 && (c.inputs[2].dtype != DType::FP16 || c.inputs[2].rank != 2 || c.inputs[2].dims[0] != E || c.inputs[2].dims[1] != H))
                    return Status::error(StatusCode::VerifyFailed, "moe_down_i8: w_scale mismatch");
                if (!c.explicit_outputs.empty() && !TensorDesc::make_dense(DType::BF16, {x.dims[0], H}).same_shape_and_dtype(c.explicit_outputs[0]))
                    return Status::error(StatusCode::VerifyFailed, "moe_down: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [gu, i8](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& x = c.inputs[0]; const TensorDesc& w = c.inputs[1];
            const int64_t M = x.dims[0];
            const int64_t N = gu ? (w.dims[1] / 2) : w.dims[1];
            out.clear(); out.push_back(TensorDesc::make_dense(DType::BF16, {M, N}));
            return Status::ok();
        };
        return registry.register_op(std::move(s));
    };
    if (Status st = reg_moe_op("moe_gu", true, false); !st) return st;
    if (Status st = reg_moe_op("moe_gu_i8", true, true); !st) return st;
    if (Status st = reg_moe_op("moe_down", false, false); !st) return st;
    if (Status st = reg_moe_op("moe_down_i8", false, true); !st) return st;
    {
        // Additive v2 op: core.moe_gu_i8_preq@v2 consumes pre-quantized per-token
        // activation (x_q/x_scale) and performs the top-1 INT8 gate/up projection.
        OpSchema s;
        s.domain = "core"; s.name = "moe_gu_i8_preq"; s.since_version = 2;
        s.min_inputs = 5; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x_q", dtype_bit(DType::INT32), false, false},
                    {"x_scale", dtype_bit(DType::FP32), false, false},
                    {"w", dtype_bit(DType::INT8), false, false},
                    {"w_scale", dtype_bit(DType::FP16), false, false},
                    {"idx", dtype_bit(DType::INT32), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& xq = c.inputs[0];
            const TensorDesc& xs = c.inputs[1];
            const TensorDesc& w = c.inputs[2];
            const TensorDesc& ws = c.inputs[3];
            const TensorDesc& idx = c.inputs[4];
            if (xq.rank != 2 || xq.dims[0] <= 0 || xq.dims[1] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.moe_gu_i8_preq@v2: x_q [M,K/4] INT32 required");
            if (xs.rank != 2 || xs.dims[0] != xq.dims[0] || xs.dims[1] != 1)
                return Status::error(StatusCode::VerifyFailed, "core.moe_gu_i8_preq@v2: x_scale [M,1] FP32 required");
            if (w.rank != 3 || (w.dims[1] % 2) != 0)
                return Status::error(StatusCode::VerifyFailed, "core.moe_gu_i8_preq@v2: w must be 3D [E,2I,K]");
            const int64_t H = w.dims[2];
            if (xq.dims[1] * 4 != H)
                return Status::error(StatusCode::VerifyFailed, "core.moe_gu_i8_preq@v2: x_q K mismatch");
            if (ws.rank != 2 || ws.dims[0] != w.dims[0] || ws.dims[1] != w.dims[1])
                return Status::error(StatusCode::VerifyFailed, "core.moe_gu_i8_preq@v2: w_scale mismatch");
            if (idx.rank != 1 || idx.dims[0] != xq.dims[0])
                return Status::error(StatusCode::VerifyFailed, "core.moe_gu_i8_preq@v2: idx mismatch");
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {xq.dims[0], w.dims[1] / 2}).same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.moe_gu_i8_preq@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const TensorDesc& xq = c.inputs[0];
            const TensorDesc& w = c.inputs[2];
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {xq.dims[0], w.dims[1] / 2}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    // Additive v2 op: core.argmax@v2 returns the lowest-index argmax of BF16 logits [M, N].
    // Used to pick greedy decode tokens on-device so the host only copies 4 bytes back.
    OpSchema amax;
    amax.domain = "core";
    amax.name = "argmax";
    amax.since_version = 2;
    amax.min_inputs = 1;
    amax.max_inputs = 1;
    amax.min_outputs = 1;
    amax.max_outputs = 1;
    amax.inputs = {{"x", dtype_bit(DType::BF16), false, false}};
    amax.outputs = {{"index", dtype_bit(DType::INT32), false, false}};
    amax.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    amax.verify = [](const OpCallView& c) {
        const TensorDesc& x = c.inputs[0];
        if (x.rank != 2 || x.dims[0] <= 0 || x.dims[1] <= 0) {
            return Status::error(StatusCode::VerifyFailed, "core.argmax@v2: x must be BF16 [M, N] with M,N > 0");
        }
        if (!c.explicit_outputs.empty() &&
            !TensorDesc::make_dense(DType::INT32, {x.dims[0]}).same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.argmax@v2: output must be INT32[M]");
        }
        return Status::ok();
    };
    amax.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::INT32, {c.inputs[0].dims[0]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(amax)); !st) return st;

    // Additive v2 op: core.moe_i4_w4a8_down_reduce@v2 fuses M=1 g32_a128 MoE down
    // projection with the top-k weighted reduction into [M, H] BF16.
    OpSchema mdr;
    mdr.domain = "core";
    mdr.name = "moe_i4_w4a8_down_reduce";
    mdr.since_version = 2;
    mdr.min_inputs = 7;
    mdr.max_inputs = 7;
    mdr.min_outputs = 1;
    mdr.max_outputs = 1;
    mdr.inputs = {
        {"x_q", dtype_bit(DType::INT32), false, false},
        {"x_scale", dtype_bit(DType::FP32), false, false},
        {"x_sum", dtype_bit(DType::INT32), false, false},
        {"topk_ids", dtype_bit(DType::INT32), false, false},
        {"topk_w", dtype_bit(DType::FP32), false, false},
        {"wd", dtype_bit(DType::INT4_SYM_G), false, false},
        {"wsd", dtype_bit(DType::FP16), false, false},
    };
    mdr.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
    mdr.attrs = {
        {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(32)},
        {"act_group_size", AttrKind::I64, false, true, static_cast<int64_t>(128)},
        {"trans_b", AttrKind::Bool, false, true, true},
    };
    mdr.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
    mdr.verify = [verify_moe_i4_w](const OpCallView& c) {
        if (!c.attrs.get_bool("trans_b", true)) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down_reduce@v2: trans_b must be true");
        }
        const TensorDesc& xq = c.inputs[0];
        const TensorDesc& xs = c.inputs[1];
        const TensorDesc& xsum = c.inputs[2];
        const TensorDesc& ids = c.inputs[3];
        const TensorDesc& wts = c.inputs[4];
        const TensorDesc& wd = c.inputs[5];
        const TensorDesc& wsd = c.inputs[6];
        if (xq.rank != 2 || xs.rank != 2 || xsum.rank != 2 || ids.rank != 2 || wts.rank != 2) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down_reduce@v2: rank mismatch");
        }
        const int64_t m = ids.dims[0];
        const int64_t top_k = ids.dims[1];
        if (m != 1 || top_k <= 0 || wts.dims[0] != m || wts.dims[1] != top_k ||
            wts.dtype != DType::FP32) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down_reduce@v2: requires M=1 and FP32 topk_w [1, top_k]");
        }
        const int64_t pairs = m * top_k;
        const int64_t h_dim = wd.dims[1];
        const int64_t k_dim = wd.dims[2];
        const int64_t g_w = c.attrs.get_i64("group_size", 32);
        const int64_t raw_ag = c.attrs.get_i64("act_group_size", 128);
        const int64_t eff_ag = (raw_ag <= 0) ? k_dim : raw_ag;
        if (g_w != 32 || eff_ag != 128 || k_dim <= 0 || (k_dim % 128) != 0 || xq.dims[0] != pairs ||
            xq.dims[1] != k_dim / 4) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down_reduce@v2: g32_a128 shape/attr mismatch");
        }
        if (Status st = verify_moe_i4_w(wd, wsd, k_dim, g_w, "core.moe_i4_w4a8_down_reduce@v2"); !st) return st;
        const int64_t sum_g = 32;
        if (xs.dims[0] != pairs || xs.dims[1] != k_dim / 128 || xsum.dims[0] != pairs ||
            xsum.dims[1] != k_dim / sum_g) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down_reduce@v2: scale/sum shape mismatch");
        }
        if (!c.explicit_outputs.empty() &&
            !TensorDesc::make_dense(DType::BF16, {m, h_dim}).same_shape_and_dtype(c.explicit_outputs[0])) {
            return Status::error(StatusCode::VerifyFailed, "core.moe_i4_w4a8_down_reduce@v2: output mismatch");
        }
        return Status::ok();
    };
    mdr.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
        out.clear();
        out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[3].dims[0], c.inputs[5].dims[1]}));
        return Status::ok();
    };
    if (Status st = registry.register_op(std::move(mdr)); !st) return st;

    {
        OpSchema ltap;
        ltap.domain = "core";
        ltap.name = "les_tap";
        ltap.since_version = 2;
        ltap.min_inputs = 5;
        ltap.max_inputs = 5;
        ltap.min_outputs = 1;
        ltap.max_outputs = 1;
        ltap.inputs = {
            {"src", dtype_bit(DType::FP32) | dtype_bit(DType::INT32), false, false},
            {"dst", dtype_bit(DType::INT32), false, true},
            {"seq_in", dtype_bit(DType::INT32), false, false},
            {"doorbell_out", dtype_bit(DType::INT32), false, true},
            {"dep", dtype_bit(DType::FP32) | dtype_bit(DType::INT32), false, false},
        };
        ltap.outputs = {{"out", dtype_bit(DType::INT32), false, false}};
        ltap.attrs = {
            {"src_off", AttrKind::I64, false, true, static_cast<int64_t>(0)},
            {"dst_off", AttrKind::I64, false, true, static_cast<int64_t>(0)},
            {"n_words", AttrKind::I64, true, false, static_cast<int64_t>(0)},
            {"ring_doorbell", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        };
        ltap.flags = OpFlags::HipGraphSafe;
        ltap.verify = [](const OpCallView& c) {
            if (c.attrs.get_i64("n_words", 0) < 0 || c.attrs.get_i64("src_off", 0) < 0 ||
                c.attrs.get_i64("dst_off", 0) < 0) {
                return Status::error(StatusCode::VerifyFailed, "core.les_tap@v2: invalid attrs");
            }
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::INT32, {1}).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.les_tap@v2: output mismatch");
            }
            return Status::ok();
        };
        ltap.infer_outputs = [](const OpCallView&, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::INT32, {1}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(ltap)); !st) return st;
    }

    {
        OpSchema mples;
        mples.domain = "core";
        mples.name = "moe_page_remap_les";
        mples.since_version = 2;
        mples.min_inputs = 7;
        mples.max_inputs = 7;
        mples.min_outputs = 1;
        mples.max_outputs = 1;
        mples.inputs = {
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"host_pool", dtype_bit(DType::INT32), false, false},
            {"vram_pool", dtype_bit(DType::INT32), false, true},
            {"plane_meta", dtype_bit(DType::INT32), false, false},
            {"state", dtype_bit(DType::INT32), false, true},
            {"pf_meta", dtype_bit(DType::INT32), false, true},
            {"seq_in", dtype_bit(DType::INT32), false, false},
        };
        mples.outputs = {{"slot_ids", dtype_bit(DType::INT32), false, false}};
        mples.attrs = {
            {"num_experts", AttrKind::I64, true, false, static_cast<int64_t>(0)},
            {"n_total", AttrKind::I64, true, false, static_cast<int64_t>(0)},
            {"max_moves", AttrKind::I64, true, false, static_cast<int64_t>(0)},
            {"num_planes", AttrKind::I64, false, true, static_cast<int64_t>(4)},
            {"splits", AttrKind::I64, false, true, static_cast<int64_t>(4)},
            {"src_total_u4", AttrKind::I64, true, false, static_cast<int64_t>(0)},
            {"dst_total_u4", AttrKind::I64, true, false, static_cast<int64_t>(0)},
            {"pf_k", AttrKind::I64, true, false, static_cast<int64_t>(0)},
        };
        mples.flags = OpFlags::HipGraphSafe;
        mples.verify = [](const OpCallView& c) {
            const TensorDesc& ids = c.inputs[0];
            const int64_t ne = c.attrs.get_i64("num_experts", 0);
            const int64_t nt = c.attrs.get_i64("n_total", 0);
            const int64_t mm = c.attrs.get_i64("max_moves", 0);
            const int64_t pfk = c.attrs.get_i64("pf_k", 0);
            const int64_t np = c.attrs.get_i64("num_planes", 4);
            const int64_t sp = c.attrs.get_i64("splits", 4);
            const int64_t su = c.attrs.get_i64("src_total_u4", 0);
            const int64_t du = c.attrs.get_i64("dst_total_u4", 0);
            if (ids.rank != 2 || ids.dims[0] <= 0 || ids.dims[1] <= 0 ||
                ne <= 0 || ne > 1024 || nt <= 0 || nt > ne || pfk <= 0 || pfk >= nt ||
                mm <= 0 || mm > ne || np <= 0 || np > 16 || sp <= 0 || sp > 64 ||
                su <= 0 || du <= 0) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap_les@v2: invalid shape or attrs");
            }
            if (c.inputs[3].rank != 1 || c.inputs[3].dims[0] < np * 7) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap_les@v2: plane_meta too small");
            }
            if (c.inputs[4].rank != 1 || c.inputs[4].dims[0] < (3 * ne + 3 * nt + 5 + pfk)) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap_les@v2: state buffer too small");
            }
            if (c.inputs[5].rank != 1 || c.inputs[5].dims[0] < (6 + 3 * pfk)) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap_les@v2: pf_meta too small");
            }
            if (!c.explicit_outputs.empty() && !ids.same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.moe_page_remap_les@v2: output mismatch");
            }
            return Status::ok();
        };
        mples.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(c.inputs[0]);
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(mples)); !st) return st;
    }

    {
        OpSchema s;
        s.domain = "core";
        s.name = "lfm3_shortconv";
        s.since_version = 2;
        s.min_inputs = 4;
        s.max_inputs = 4;
        s.min_outputs = 1;
        s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w", dtype_bit(DType::BF16), false, false},
            {"state", dtype_bit(DType::BF16), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& st = c.inputs[2];
            const TensorDesc& pos = c.inputs[3];
            if (x.rank != 2 || w.rank != 3 || st.rank != 2 || pos.rank != 1 || pos.dtype != DType::INT32 ||
                pos.dims[0] != x.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv@v2: rank mismatch");
            }
            const bool k_ok = (w.dims[2] == 7 && st.dims[0] == 6) || (w.dims[2] == 3 && st.dims[0] == 2);
            if (x.dims[1] <= 0 || w.dims[0] != x.dims[1] || w.dims[1] != 1 || !k_ok ||
                st.dims[1] != x.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv@v2: shape mismatch (expects K=3/state=2 or K=7/state=6)");
            }
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {x.dims[0], x.dims[1]}).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    {
        // Tree-verify LFM3 short convolution: each row's window follows tree parents into state.
        OpSchema s;
        s.domain = "core";
        s.name = "lfm3_shortconv_tree";
        s.since_version = 2;
        s.min_inputs = 5;
        s.max_inputs = 5;
        s.min_outputs = 1;
        s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w", dtype_bit(DType::BF16), false, false},
            {"state", dtype_bit(DType::BF16), false, false},
            {"parent", dtype_bit(DType::INT32), false, false},
            {"depth", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& st = c.inputs[2];
            const TensorDesc& par = c.inputs[3];
            const TensorDesc& dep = c.inputs[4];
            if (x.rank != 2 || w.rank != 3 || st.rank != 2 || par.rank != 1 || dep.rank != 1 ||
                par.dtype != DType::INT32 || dep.dtype != DType::INT32 ||
                par.dims[0] != x.dims[0] || dep.dims[0] != x.dims[0]) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv_tree@v2: rank mismatch");
            }
            if (x.dims[1] <= 0 || w.dims[0] != x.dims[1] || w.dims[1] != 1 || w.dims[2] != 7 ||
                st.dims[0] != 6 || st.dims[1] != x.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv_tree@v2: shape mismatch");
            }
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {x.dims[0], x.dims[1]}).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv_tree@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    {
        // Additive v2 op: DFlash2 block-local dynamic causal depthwise convolution (2 taps).
        // y[m,c] = (base[side,0,c] + dyn[m,side,0,g])*x[m,c]
        //        + (base[side,1,c] + dyn[m,side,1,g])*x[m-1,c], g = c / group_size.
        OpSchema s;
        s.domain = "core";
        s.name = "dflash2_dconv";
        s.since_version = 2;
        s.min_inputs = 3;
        s.max_inputs = 3;
        s.min_outputs = 1;
        s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"dyn", dtype_bit(DType::BF16), false, false},
            {"base", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, static_cast<int64_t>(16)},
            {"side", AttrKind::I64, false, true, static_cast<int64_t>(0)},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& d = c.inputs[1];
            const TensorDesc& b = c.inputs[2];
            if (x.dtype != DType::BF16 || d.dtype != DType::BF16 || b.dtype != DType::BF16)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_dconv@v2: inputs must be BF16");
            if (x.rank != 2 || d.rank != 2 || b.rank != 3)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_dconv@v2: ranks x[2], dyn[2], base[3]");
            const int64_t M = x.dims[0], H = x.dims[1];
            const int64_t gs = c.attrs.get_i64("group_size", 16);
            const int64_t side = c.attrs.get_i64("side", 0);
            if (M <= 0 || H <= 0 || gs <= 0 || (H % gs) != 0)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_dconv@v2: invalid group_size/H");
            if (side != 0 && side != 1)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_dconv@v2: side must be 0 or 1");
            if (b.dims[0] != 2 || b.dims[1] != 2 || b.dims[2] != H)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_dconv@v2: base must be [2,2,H]");
            if (d.dims[0] != M || d.dims[1] != 4 * (H / gs))
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_dconv@v2: dyn must be [M, 4*(H/group_size)]");
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {M, H}).same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_dconv@v2: output must be BF16 [M,H]");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    {
        // DFlash2 per-row exact top-k over BF16 logits.
        OpSchema s;
        s.domain = "core"; s.name = "dflash2_topk"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 1; s.min_outputs = 3; s.max_outputs = 3;
        s.inputs = {{"logits", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"cand", dtype_bit(DType::INT32), false, false},
                     {"unary", dtype_bit(DType::FP32), false, false},
                     {"mass", dtype_bit(DType::FP32), false, false}};
        s.attrs = {{"start_row", AttrKind::I64, false, true, static_cast<int64_t>(1)},
                   {"top_k", AttrKind::I64, false, true, static_cast<int64_t>(16)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& lg = c.inputs[0];
            if (lg.dtype != DType::BF16 || lg.rank != 2 || lg.dims[0] <= 1 || lg.dims[1] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_topk@v2: logits must be BF16 [M>1, V]");
            const int64_t sr = c.attrs.get_i64("start_row", 1);
            const int64_t k = c.attrs.get_i64("top_k", 16);
            if (sr < 0 || sr >= lg.dims[0] || k != 16 || k > lg.dims[1])
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_topk@v2: unsupported start_row/top_k");
            const int64_t rows = lg.dims[0] - sr;
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 3 ||
                    !TensorDesc::make_dense(DType::INT32, {rows, k}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::FP32, {rows, k}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::FP32, {rows}).same_shape_and_dtype(c.explicit_outputs[2]))
                    return Status::error(StatusCode::VerifyFailed, "core.dflash2_topk@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const int64_t sr = c.attrs.get_i64("start_row", 1);
            const int64_t k = c.attrs.get_i64("top_k", 16);
            const int64_t rows = c.inputs[0].dims[0] - sr;
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::INT32, {rows, k}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {rows, k}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {rows}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // Per-row BF16 argmax plus top1-top2 margin (DFlash2 verify near-tie fallback).
        OpSchema s;
        s.domain = "core"; s.name = "dflash2_top2"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 1; s.min_outputs = 2; s.max_outputs = 2;
        s.inputs = {{"logits", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"argmax", dtype_bit(DType::INT32), false, false},
                     {"margin", dtype_bit(DType::FP32), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& lg = c.inputs[0];
            if (lg.dtype != DType::BF16 || lg.rank != 2 || lg.dims[0] <= 0 || lg.dims[1] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_top2@v2: logits must be BF16 [M>0, N>0]");
            const int64_t M = lg.dims[0];
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 2 ||
                    !TensorDesc::make_dense(DType::INT32, {M}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::FP32, {M}).same_shape_and_dtype(c.explicit_outputs[1]))
                    return Status::error(StatusCode::VerifyFailed, "core.dflash2_top2@v2: output mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::INT32, {c.inputs[0].dims[0]}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {c.inputs[0].dims[0]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // DFlash2 candidate-selector transition lattice (rank-256 codebooks).
        OpSchema s;
        s.domain = "core"; s.name = "dflash2_lattice"; s.since_version = 2;
        s.min_inputs = 7; s.max_inputs = 7; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"predecessor_codebook", dtype_bit(DType::BF16), false, false},
            {"successor_codebook", dtype_bit(DType::BF16), false, false},
            {"hidden_proj", dtype_bit(DType::BF16), false, false},
            {"cand", dtype_bit(DType::INT32), false, false},
            {"unary", dtype_bit(DType::FP32), false, false},
            {"mass", dtype_bit(DType::FP32), false, false},
            {"anchor_token", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"scores", dtype_bit(DType::FP32), false, false}};
        s.attrs = {{"start_row", AttrKind::I64, false, true, static_cast<int64_t>(1)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& p = c.inputs[0];
            const TensorDesc& s = c.inputs[1];
            const TensorDesc& hp = c.inputs[2];
            const TensorDesc& cand = c.inputs[3];
            const TensorDesc& un = c.inputs[4];
            const TensorDesc& mass = c.inputs[5];
            const TensorDesc& anc = c.inputs[6];
            if (p.dtype != DType::BF16 || s.dtype != DType::BF16 || hp.dtype != DType::BF16 ||
                p.rank != 2 || s.rank != 2 || hp.rank != 2 || cand.rank != 2 || un.rank != 2 ||
                mass.rank != 1 || anc.rank != 1 || anc.dims[0] != 1 ||
                cand.dtype != DType::INT32 || un.dtype != DType::FP32 || mass.dtype != DType::FP32 ||
                anc.dtype != DType::INT32)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_lattice@v2: invalid dtypes/ranks");
            const int64_t V = p.dims[0], R = p.dims[1];
            const int64_t sr = c.attrs.get_i64("start_row", 1);
            if (V <= 0 || R != 256 || s.dims[0] != V || s.dims[1] != R || hp.dims[1] != R ||
                sr < 0 || sr >= hp.dims[0] || cand.dims[1] != 16 || un.dims[1] != 16 ||
                cand.dims[0] != hp.dims[0] - sr || un.dims[0] != cand.dims[0] ||
                mass.dims[0] != cand.dims[0])
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_lattice@v2: shape mismatch (rank 256, top_k 16)");
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::FP32, {cand.dims[0], 16, 16}).same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_lattice@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::FP32, {c.inputs[3].dims[0], 16, 16}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // DFlash2 best-first draft tree selection from the normalized selector lattice.
        OpSchema s;
        s.domain = "core"; s.name = "dflash2_tree"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 4; s.max_outputs = 4;
        s.inputs = {
            {"lpo", dtype_bit(DType::FP32), false, false},
            {"cand", dtype_bit(DType::INT32), false, false},
            {"anchor_token", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {
            {"tree_tokens", dtype_bit(DType::INT32), false, false},
            {"tree_parent", dtype_bit(DType::INT32), false, false},
            {"tree_depth", dtype_bit(DType::INT32), false, false},
            {"tree_anc", dtype_bit(DType::INT32), false, false},
        };
        s.attrs = {{"nodes", AttrKind::I64, false, true, static_cast<int64_t>(15)},
                   {"max_depth", AttrKind::I64, false, true, static_cast<int64_t>(15)}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& lpo = c.inputs[0];
            const TensorDesc& cand = c.inputs[1];
            const TensorDesc& anc = c.inputs[2];
            if (lpo.dtype != DType::FP32 || lpo.rank != 3 || lpo.dims[2] != 16 ||
                cand.dtype != DType::INT32 || cand.rank != 2 || cand.dims[1] != 16 ||
                anc.dtype != DType::INT32 || anc.rank != 1 || anc.dims[0] != 1 ||
                lpo.dims[0] != cand.dims[0] || lpo.dims[1] != 16 || lpo.dims[0] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_tree@v2: shape mismatch");
            const int64_t B = cand.dims[0] + 1;
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 4)
                    return Status::error(StatusCode::VerifyFailed, "core.dflash2_tree@v2: output mismatch");
                for (int i = 0; i < 4; ++i) {
                    if (!TensorDesc::make_dense(DType::INT32, {B}).same_shape_and_dtype(c.explicit_outputs[i]))
                        return Status::error(StatusCode::VerifyFailed, "core.dflash2_tree@v2: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const int64_t B = c.inputs[1].dims[0] + 1;
            out.clear();
            for (int i = 0; i < 4; ++i) out.push_back(TensorDesc::make_dense(DType::INT32, {B}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // DFlash2 row gather (BF16 [M,H] by INT32 [M] row map).
        OpSchema s;
        s.domain = "core"; s.name = "dflash2_gather_rows"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"src", dtype_bit(DType::BF16), false, false},
            {"rows", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& src = c.inputs[0];
            const TensorDesc& rows = c.inputs[1];
            if (src.dtype != DType::BF16 || src.rank != 2 || rows.dtype != DType::INT32 ||
                rows.rank != 1 || rows.dims[0] != src.dims[0] || src.dims[0] <= 0 || src.dims[1] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_gather_rows@v2: shape mismatch");
            if (!c.explicit_outputs.empty() && !src.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.dflash2_gather_rows@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // Tree verify KV compaction along an accepted path (in-place on k/v caches starting at base_pos[0]).
        OpSchema s;
        s.domain = "core"; s.name = "kv_tree_compact"; s.since_version = 2;
        s.min_inputs = 5; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"k_cache", dtype_bit(DType::BF16), false, true},
            {"v_cache", dtype_bit(DType::BF16), false, true},
            {"path", dtype_bit(DType::INT32), false, false},
            {"count", dtype_bit(DType::INT32), false, false},
            {"base_pos", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"status", dtype_bit(DType::INT32), false, false}};
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& k = c.inputs[0];
            const TensorDesc& v = c.inputs[1];
            const TensorDesc& path = c.inputs[2];
            const TensorDesc& cnt = c.inputs[3];
            const TensorDesc& base = c.inputs[4];
            if (k.dtype != DType::BF16 || v.dtype != DType::BF16 || !k.same_shape(v) ||
                k.rank != 3 || k.dims[0] <= 0 || k.dims[1] <= 0 || k.dims[2] <= 0 ||
                path.dtype != DType::INT32 || path.rank != 1 || path.dims[0] <= 0 ||
                cnt.dtype != DType::INT32 || cnt.rank != 1 || cnt.dims[0] != 1 ||
                base.dtype != DType::INT32 || base.rank != 1 || base.dims[0] <= 0)
                return Status::error(StatusCode::VerifyFailed, "core.kv_tree_compact@v2: shape mismatch");
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::INT32, {1}).same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.kv_tree_compact@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(TensorDesc::make_dense(DType::INT32, {1})); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        // LFM3 short-conv verify commit: state_out = last 6 of (backup_state, gated[0..n)).
        OpSchema s;
        s.domain = "core"; s.name = "lfm3_shortconv_commit"; s.since_version = 2;
        s.min_inputs = 4; s.max_inputs = 4; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"state_backup", dtype_bit(DType::BF16), false, false},
            {"gated", dtype_bit(DType::BF16), false, false},
            {"count", dtype_bit(DType::INT32), false, false},
            {"path", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"state_out", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& b = c.inputs[0];
            const TensorDesc& g = c.inputs[1];
            const TensorDesc& cnt = c.inputs[2];
            if (b.dtype != DType::BF16 || g.dtype != DType::BF16 || b.rank != 2 ||
                (b.dims[0] != 6 && b.dims[0] != 2) ||
                g.rank != 2 || g.dims[1] != b.dims[1] || g.dims[0] <= 0 ||
                cnt.dtype != DType::INT32 || cnt.rank != 1 || cnt.dims[0] != 1)
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv_commit@v2: shape mismatch");
            if (c.inputs.size() >= 4) {
                const TensorDesc& path = c.inputs[3];
                if (path.dtype != DType::INT32 || path.rank != 1 || path.dims[0] != g.dims[0])
                    return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv_commit@v2: path must be INT32[M]");
            } else {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv_commit@v2: missing path");
            }
            if (!c.explicit_outputs.empty() && !b.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_shortconv_commit@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(c.inputs[0]);
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    // Additive v2 ops for LFM3-VL / LFM3-Omni vision tower (and general LayerNorm / bias+GELU).
    {
        OpSchema s;
        s.domain = "core"; s.name = "layernorm"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"weight", dtype_bit(DType::BF16), false, false},
            {"bias", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-6}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& b = c.inputs[2];
            if (x.dtype != DType::BF16 || w.dtype != DType::BF16 || b.dtype != DType::BF16 ||
                x.rank != 2 || w.rank != 1 || b.rank != 1 ||
                w.dims[0] != x.dims[1] || b.dims[0] != x.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.layernorm@v2: expected BF16 [M,C], [C], [C]");
            }
            if (!c.explicit_outputs.empty() && !x.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.layernorm@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    for (const char* bname : {"bias_gelu", "bias_add"}) {
        OpSchema s;
        s.domain = "core"; s.name = bname; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"bias", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& b = c.inputs[1];
            if (x.dtype != DType::BF16 || b.dtype != DType::BF16 || x.rank != 2 || b.rank != 1 || b.dims[0] != x.dims[1])
                return Status::error(StatusCode::VerifyFailed, "core.bias_*@v2: expected BF16 [M,C], [C]");
            if (!c.explicit_outputs.empty() && !x.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.bias_*@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lfm3_vision_conv2d"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"bg", dtype_bit(DType::BF16), false, false},
            {"cg", dtype_bit(DType::BF16), false, false},
            {"weight", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"height", AttrKind::I64, true, false, int64_t{0}},
            {"width", AttrKind::I64, true, false, int64_t{0}},
            {"merge_size", AttrKind::I64, false, true, int64_t{2}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) {
            const TensorDesc& bg = c.inputs[0];
            const TensorDesc& cg = c.inputs[1];
            const TensorDesc& w = c.inputs[2];
            if (bg.dtype != DType::BF16 || cg.dtype != DType::BF16 || w.dtype != DType::BF16 ||
                bg.rank != 2 || !bg.same_shape(cg) || w.rank != 4 ||
                w.dims[0] != bg.dims[1] || w.dims[1] != 1 || w.dims[2] != 3 || w.dims[3] != 3) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_vision_conv2d@v2: expected BF16 [N,C], [N,C], [C,1,3,3]");
            }
            if (!c.explicit_outputs.empty() && !bg.same_shape_and_dtype(c.explicit_outputs[0]))
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_vision_conv2d@v2: output mismatch");
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lfm3_audio_shortconv"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"bcx", dtype_bit(DType::BF16), false, false},
            {"weight", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& bcx = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            if (bcx.dtype != DType::BF16 || w.dtype != DType::BF16 ||
                bcx.rank != 2 || bcx.dims[1] % 3 != 0 ||
                w.rank != 3 || w.dims[0] != bcx.dims[1] / 3 || w.dims[1] != 1 || w.dims[2] != 3) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_audio_shortconv@v2: expected BF16 [M,3*C], [C,1,3]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1] / 3}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "dflare_fuse_norm"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"tap0", dtype_bit(DType::BF16), false, false},
            {"tap1", dtype_bit(DType::BF16), false, false},
            {"tap2", dtype_bit(DType::BF16), false, false},
            {"tap3", dtype_bit(DType::BF16), false, false},
            {"fuse_w", dtype_bit(DType::BF16), false, false},
            {"norm_w", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"row", AttrKind::I64, false}, {"eps", AttrKind::F64, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& t0 = c.inputs[0];
            if (t0.dtype != DType::BF16 || t0.rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.dflare_fuse_norm@v2: expected BF16 [M,H] taps");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "dflare_rnn_gates"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"state", dtype_bit(DType::BF16), false, false},
            {"prev_emb", dtype_bit(DType::BF16), false, false},
            {"hidden", dtype_bit(DType::BF16), false, false},
            {"ctx", dtype_bit(DType::BF16), false, false},
            {"rnn_w", dtype_bit(DType::BF16), false, false},
            {"rnn_b", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"next_state", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            if (c.inputs[0].dtype != DType::BF16 || c.inputs[0].rank != 2 ||
                c.inputs[2].dtype != DType::BF16 || c.inputs[2].rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.dflare_rnn_gates@v2: expected BF16 [1,R] and [1,H]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {1, c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "dflare_emb_i8"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"w1", dtype_bit(DType::INT8), false, false},
            {"w1_scales", dtype_bit(DType::FP16), false, false},
            {"idx", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            if (c.inputs[0].dtype != DType::INT8 || c.inputs[0].rank != 2 ||
                c.inputs[1].dtype != DType::FP16 || c.inputs[1].rank != 1 ||
                c.inputs[2].dtype != DType::INT32 || c.inputs[2].rank != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.dflare_emb_i8@v2: expected INT8 [V,R], FP16 [V], INT32 [1]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {1, c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lfm3_audio_sdpa"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"q", dtype_bit(DType::BF16), false, false},
            {"k", dtype_bit(DType::BF16), false, false},
            {"v", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"scale", AttrKind::F64, false, true, 0.0},
            {"sliding_window", AttrKind::I64, false, true, int64_t{0}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& k = c.inputs[1];
            const TensorDesc& v = c.inputs[2];
            if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
                q.rank != 3 || k.rank != 3 || !k.same_shape(v) ||
                q.dims[0] != k.dims[0] || q.dims[2] != k.dims[2] ||
                q.dims[2] > 128 || q.dims[1] % k.dims[1] != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.lfm3_audio_sdpa@v2: expected BF16 [M,HQ,D], [M,HKV,D], [M,HKV,D] with D<=128");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear(); out.push_back(c.inputs[0]); return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    // Additive v2 op: core.dory2_gdp@v2 runs Dory2's Gated DeltaProduct recurrence
    // (L2-normed Q/K, fused softplus/exp/sigmoid gates, m=3 Householder updates, in-place FP32 state).
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_gdp"; s.since_version = 2;
        s.min_inputs = 8; s.max_inputs = 8;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"q", dtype_bit(DType::BF16), false, false},
            {"k", dtype_bit(DType::BF16), false, false},
            {"v", dtype_bit(DType::BF16), false, false},
            {"a", dtype_bit(DType::BF16), false, false},
            {"b", dtype_bit(DType::BF16), false, false},
            {"a_log", dtype_bit(DType::BF16), false, false},
            {"dt_bias", dtype_bit(DType::BF16), false, false},
            {"state", dtype_bit(DType::FP32), false, true},
        };
        s.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::HipGraphSafe; // Not Pure: mutates FP32 state in-place.
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& k = c.inputs[1];
            const TensorDesc& v = c.inputs[2];
            const TensorDesc& a = c.inputs[3];
            const TensorDesc& b = c.inputs[4];
            const TensorDesc& al = c.inputs[5];
            const TensorDesc& dt = c.inputs[6];
            const TensorDesc& st = c.inputs[7];
            if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
                a.dtype != DType::BF16 || b.dtype != DType::BF16 || al.dtype != DType::BF16 ||
                dt.dtype != DType::BF16 || st.dtype != DType::FP32) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp@v2: expected BF16 activations/gates and FP32 state");
            }
            if (q.rank != 3 || k.rank != 4 || v.rank != 4 || a.rank != 2 || b.rank != 3 ||
                al.rank != 1 || dt.rank != 1 || st.rank != 3) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp@v2: rank mismatch");
            }
            const int64_t M = q.dims[0], KH = q.dims[1], DK = q.dims[2];
            const int64_t m = k.dims[1];
            const int64_t VH = v.dims[2], DV = v.dims[3];
            if (M < 0 || KH <= 0 || VH <= 0 || (VH % KH) != 0 || DK != 64 || DV != 32 || m != 3) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp@v2: requires DK=64, DV=32, m=3, VH % KH == 0");
            }
            if (k.dims[0] != M || k.dims[2] != KH || k.dims[3] != DK ||
                v.dims[0] != M || v.dims[1] != m ||
                a.dims[0] != M || a.dims[1] != VH ||
                b.dims[0] != M || b.dims[1] != m || b.dims[2] != VH ||
                al.dims[0] != VH || dt.dims[0] != VH ||
                st.dims[0] != VH || st.dims[1] != DK || st.dims[2] != DV) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp@v2: dimension mismatch across inputs");
            }
            if (!c.explicit_outputs.empty()) {
                const TensorDesc exp = TensorDesc::make_dense(DType::BF16, {M, VH, DV});
                if (!exp.same_shape_and_dtype(c.explicit_outputs[0])) {
                    return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp@v2: output must be BF16 [M, VH, 32]");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[2].dims[2], c.inputs[2].dims[3]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    // Additive v2 op: core.dory2_gdp_snap@v2 mirrors dory2_gdp@v2 and writes per-token
    // post-step FP32 states for t < snap.dims[0] into snap[t, slot * stride ..].
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_gdp_snap"; s.since_version = 2;
        s.min_inputs = 9; s.max_inputs = 9;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"q", dtype_bit(DType::BF16), false, false},
            {"k", dtype_bit(DType::BF16), false, false},
            {"v", dtype_bit(DType::BF16), false, false},
            {"a", dtype_bit(DType::BF16), false, false},
            {"b", dtype_bit(DType::BF16), false, false},
            {"a_log", dtype_bit(DType::BF16), false, false},
            {"dt_bias", dtype_bit(DType::BF16), false, false},
            {"state", dtype_bit(DType::FP32), false, true},
            {"snap", dtype_bit(DType::FP32), false, true},
        };
        s.outputs = {{"out", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"slot", AttrKind::I64, true, false, int64_t{0}},
            {"n_slots", AttrKind::I64, true, false, int64_t{1}},
        };
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& q = c.inputs[0];
            const TensorDesc& k = c.inputs[1];
            const TensorDesc& v = c.inputs[2];
            const TensorDesc& a = c.inputs[3];
            const TensorDesc& b = c.inputs[4];
            const TensorDesc& al = c.inputs[5];
            const TensorDesc& dt = c.inputs[6];
            const TensorDesc& st = c.inputs[7];
            const TensorDesc& sn = c.inputs[8];
            if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
                a.dtype != DType::BF16 || b.dtype != DType::BF16 || al.dtype != DType::BF16 ||
                dt.dtype != DType::BF16 || st.dtype != DType::FP32 || sn.dtype != DType::FP32) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp_snap@v2: dtype mismatch");
            }
            if (q.rank != 3 || k.rank != 4 || v.rank != 4 || a.rank != 2 || b.rank != 3 ||
                al.rank != 1 || dt.rank != 1 || st.rank != 3 || sn.rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp_snap@v2: rank mismatch");
            }
            const int64_t M = q.dims[0], KH = q.dims[1], DK = q.dims[2];
            const int64_t m = k.dims[1], VH = v.dims[2], DV = v.dims[3];
            const int64_t slot = c.attrs.get_i64("slot", -1);
            const int64_t n_slots = c.attrs.get_i64("n_slots", 0);
            if (M < 1 || KH <= 0 || VH <= 0 || (VH % KH) != 0 || DK != 64 || DV != 32 || m != 3) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp_snap@v2: requires M>=1, DK=64, DV=32, m=3, VH % KH == 0");
            }
            if (k.dims[0] != M || k.dims[2] != KH || k.dims[3] != DK ||
                v.dims[0] != M || v.dims[1] != m ||
                a.dims[0] != M || a.dims[1] != VH ||
                b.dims[0] != M || b.dims[1] != m || b.dims[2] != VH ||
                al.dims[0] != VH || dt.dims[0] != VH ||
                st.dims[0] != VH || st.dims[1] != DK || st.dims[2] != DV) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp_snap@v2: dimension mismatch");
            }
            const int64_t stride_elems = ((VH * DK * DV) + 63) & ~int64_t{63};
            if (n_slots <= 0 || slot < 0 || slot >= n_slots || sn.dims[0] < 1 ||
                sn.dims[1] != n_slots * stride_elems) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp_snap@v2: invalid snap shape or slot");
            }
            if (!c.explicit_outputs.empty() &&
                !TensorDesc::make_dense(DType::BF16, {M, VH, DV}).same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gdp_snap@v2: output must be BF16 [M, VH, 32]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[2].dims[2], c.inputs[2].dims[3]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    // Additive v2 op: core.dory2_conv1d_silu_vkq_snap@v2 mirrors dory2_conv1d_silu_vkq@v2
    // and writes per-token post-step BF16 rolling states for m < conv_snap.dims[0].
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_conv1d_silu_vkq_snap"; s.since_version = 2;
        s.min_inputs = 9; s.max_inputs = 9;
        s.min_outputs = 3; s.max_outputs = 3;
        s.inputs = {
            {"v", dtype_bit(DType::BF16), false, false},
            {"k", dtype_bit(DType::BF16), false, false},
            {"q", dtype_bit(DType::BF16), false, false},
            {"weight", dtype_bit(DType::BF16), false, false},
            {"state_v", dtype_bit(DType::BF16), false, true},
            {"state_k", dtype_bit(DType::BF16), false, true},
            {"state_q", dtype_bit(DType::BF16), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
            {"conv_snap", dtype_bit(DType::BF16), false, true},
        };
        s.outputs = {
            {"yv", dtype_bit(DType::BF16), false, false},
            {"yk", dtype_bit(DType::BF16), false, false},
            {"yq", dtype_bit(DType::BF16), false, false},
        };
        s.attrs = {
            {"slot", AttrKind::I64, true, false, int64_t{0}},
            {"n_slots", AttrKind::I64, true, false, int64_t{1}},
        };
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& v = c.inputs[0];
            const TensorDesc& k = c.inputs[1];
            const TensorDesc& q = c.inputs[2];
            const TensorDesc& w = c.inputs[3];
            const TensorDesc& sv = c.inputs[4];
            const TensorDesc& sk = c.inputs[5];
            const TensorDesc& sq = c.inputs[6];
            const TensorDesc& pos = c.inputs[7];
            const TensorDesc& sn = c.inputs[8];
            if (v.dtype != DType::BF16 || k.dtype != DType::BF16 || q.dtype != DType::BF16 ||
                w.dtype != DType::BF16 || sv.dtype != DType::BF16 || sk.dtype != DType::BF16 ||
                sq.dtype != DType::BF16 || pos.dtype != DType::INT32 || sn.dtype != DType::BF16) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq_snap@v2: dtype mismatch");
            }
            if (v.rank != 2 || k.rank != 2 || q.rank != 2 || w.rank != 3 ||
                sv.rank != 2 || sk.rank != 2 || sq.rank != 2 || pos.rank != 1 || sn.rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq_snap@v2: rank mismatch");
            }
            const int64_t M = v.dims[0], CV = v.dims[1], CK = k.dims[1], CQ = q.dims[1];
            if (M < 1 || CV <= 0 || CK <= 0 || CQ <= 0 || (CV % 8) != 0 || (CK % 8) != 0 || (CQ % 8) != 0 ||
                k.dims[0] != M || q.dims[0] != M || pos.dims[0] != M ||
                w.dims[0] != CV + CK + CQ || w.dims[1] != 1 || w.dims[2] != 4 ||
                sv.dims[0] != 3 || sv.dims[1] != CV ||
                sk.dims[0] != 3 || sk.dims[1] != CK ||
                sq.dims[0] != 3 || sq.dims[1] != CQ) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq_snap@v2: shape mismatch");
            }
            auto a256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t{255}; };
            const int64_t slot_elems = (a256(3 * CV * 2) + a256(3 * CK * 2) + a256(3 * CQ * 2)) / 2;
            const int64_t slot = c.attrs.get_i64("slot", -1);
            const int64_t n_slots = c.attrs.get_i64("n_slots", 0);
            if (n_slots <= 0 || slot < 0 || slot >= n_slots || sn.dims[0] < 1 ||
                sn.dims[1] != n_slots * slot_elems) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq_snap@v2: invalid snap shape or slot");
            }
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 3 ||
                    !TensorDesc::make_dense(DType::BF16, {M, CV}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::BF16, {M, CK}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::BF16, {M, CQ}).same_shape_and_dtype(c.explicit_outputs[2])) {
                    return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq_snap@v2: output mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            const int64_t M = c.inputs[0].dims[0];
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[0].dims[1]}));
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[1].dims[1]}));
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[2].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    // Additive v2 ops for Dory2 mixer/MLP primitives:
    //   core.dory2_conv1d_silu@v2: K=4 causal depthwise conv1d + SiLU, zero bias, in-place state[3, C].
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_conv1d_silu"; s.since_version = 2;
        s.min_inputs = 4; s.max_inputs = 4;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"weight", dtype_bit(DType::BF16), false, false},
            {"state", dtype_bit(DType::BF16), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::HipGraphSafe; // Not Pure: mutates BF16 state[3, C] in-place.
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& st = c.inputs[2];
            const TensorDesc& pos = c.inputs[3];
            if (x.dtype != DType::BF16 || w.dtype != DType::BF16 || st.dtype != DType::BF16 || pos.dtype != DType::INT32) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu@v2: expected BF16 x/weight/state and INT32 pos");
            }
            if (x.rank != 2 || w.rank != 3 || st.rank != 2 || pos.rank != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu@v2: rank mismatch");
            }
            const int64_t M = x.dims[0], C = x.dims[1];
            if (M < 0 || C <= 0 || w.dims[0] != C || w.dims[1] != 1 || w.dims[2] != 4 ||
                st.dims[0] != 3 || st.dims[1] != C || pos.dims[0] != M) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu@v2: requires x[M,C], weight[C,1,4], state[3,C], pos[M]");
            }
            if (!c.explicit_outputs.empty()) {
                const TensorDesc exp = TensorDesc::make_dense(DType::BF16, {M, C});
                if (!exp.same_shape_and_dtype(c.explicit_outputs[0])) {
                    return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu@v2: output must be BF16 [M, C]");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_conv1d_silu_vkq@v2: fused [v, k, q] K=4 causal depthwise conv1d + SiLU.
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_conv1d_silu_vkq"; s.since_version = 2;
        s.min_inputs = 8; s.max_inputs = 8;
        s.min_outputs = 3; s.max_outputs = 3;
        s.inputs = {
            {"v", dtype_bit(DType::BF16), false, false},
            {"k", dtype_bit(DType::BF16), false, false},
            {"q", dtype_bit(DType::BF16), false, false},
            {"weight", dtype_bit(DType::BF16), false, false},
            {"state_v", dtype_bit(DType::BF16), false, true},
            {"state_k", dtype_bit(DType::BF16), false, true},
            {"state_q", dtype_bit(DType::BF16), false, true},
            {"pos", dtype_bit(DType::INT32), false, false},
        };
        s.outputs = {
            {"yv", dtype_bit(DType::BF16), false, false},
            {"yk", dtype_bit(DType::BF16), false, false},
            {"yq", dtype_bit(DType::BF16), false, false},
        };
        s.flags = OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& v = c.inputs[0];
            const TensorDesc& k = c.inputs[1];
            const TensorDesc& q = c.inputs[2];
            const TensorDesc& w = c.inputs[3];
            const TensorDesc& sv = c.inputs[4];
            const TensorDesc& sk = c.inputs[5];
            const TensorDesc& sq = c.inputs[6];
            const TensorDesc& pos = c.inputs[7];
            if (v.dtype != DType::BF16 || k.dtype != DType::BF16 || q.dtype != DType::BF16 ||
                w.dtype != DType::BF16 || sv.dtype != DType::BF16 || sk.dtype != DType::BF16 ||
                sq.dtype != DType::BF16 || pos.dtype != DType::INT32) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq@v2: dtype mismatch");
            }
            if (v.rank != 2 || k.rank != 2 || q.rank != 2 || w.rank != 3 ||
                sv.rank != 2 || sk.rank != 2 || sq.rank != 2 || pos.rank != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq@v2: rank mismatch");
            }
            const int64_t M = v.dims[0], CV = v.dims[1], CK = k.dims[1], CQ = q.dims[1];
            if (M < 0 || CV <= 0 || CK <= 0 || CQ <= 0 ||
                k.dims[0] != M || q.dims[0] != M || pos.dims[0] != M ||
                w.dims[0] != CV + CK + CQ || w.dims[1] != 1 || w.dims[2] != 4 ||
                sv.dims[0] != 3 || sv.dims[1] != CV ||
                sk.dims[0] != 3 || sk.dims[1] != CK ||
                sq.dims[0] != 3 || sq.dims[1] != CQ) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq@v2: shape mismatch");
            }
            if (!c.explicit_outputs.empty()) {
                if (c.explicit_outputs.size() != 3 ||
                    !TensorDesc::make_dense(DType::BF16, {M, CV}).same_shape_and_dtype(c.explicit_outputs[0]) ||
                    !TensorDesc::make_dense(DType::BF16, {M, CK}).same_shape_and_dtype(c.explicit_outputs[1]) ||
                    !TensorDesc::make_dense(DType::BF16, {M, CQ}).same_shape_and_dtype(c.explicit_outputs[2])) {
                    return Status::error(StatusCode::VerifyFailed, "core.dory2_conv1d_silu_vkq@v2: output shape/dtype mismatch");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            const int64_t M = c.inputs[0].dims[0];
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[0].dims[1]}));
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[1].dims[1]}));
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[2].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_gated_rmsnorm@v2: grouped RMSNorm + SiLU gate (FP32 accumulation).
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_gated_rmsnorm"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"z", dtype_bit(DType::BF16), false, false},
            {"weight", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"eps", AttrKind::F64, false, true, 1e-5},
            {"group_size", AttrKind::I64, false, true, int64_t{384}},
            {"gate_before_norm", AttrKind::Bool, false, true, true},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& z = c.inputs[1];
            const TensorDesc& w = c.inputs[2];
            if (x.dtype != DType::BF16 || z.dtype != DType::BF16 || w.dtype != DType::BF16) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gated_rmsnorm@v2: expected BF16 inputs");
            }
            if (x.rank != 2 || z.rank != 2 || w.rank != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gated_rmsnorm@v2: expected x[M,D], z[M,D], weight[D]");
            }
            const int64_t M = x.dims[0], D = x.dims[1];
            const int64_t G = c.attrs.get_i64("group_size", 384);
            if (M < 0 || D <= 0 || z.dims[0] != M || z.dims[1] != D || w.dims[0] != D) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gated_rmsnorm@v2: shape mismatch");
            }
            if (G <= 0 || (G % 8) != 0 || (D % G) != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_gated_rmsnorm@v2: group_size must be > 0, multiple of 8, and divide D");
            }
            if (!c.explicit_outputs.empty()) {
                const TensorDesc exp = TensorDesc::make_dense(DType::BF16, {M, D});
                if (!exp.same_shape_and_dtype(c.explicit_outputs[0])) {
                    return Status::error(StatusCode::VerifyFailed, "core.dory2_gated_rmsnorm@v2: output must be BF16 [M, D]");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.relu2@v2: elementwise relu(x)^2 (BF16).
    {
        OpSchema s;
        s.domain = "core"; s.name = "relu2"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 1;
        s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"x", dtype_bit(DType::BF16), false, false}};
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            if (x.dtype != DType::BF16) {
                return Status::error(StatusCode::VerifyFailed, "core.relu2@v2: expected BF16 input");
            }
            if (!c.explicit_outputs.empty() && !x.same_shape_and_dtype(c.explicit_outputs[0])) {
                return Status::error(StatusCode::VerifyFailed, "core.relu2@v2: output must match input shape and dtype");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            const TensorDesc& x = c.inputs[0];
            std::vector<int64_t> shp(x.rank);
            for (uint32_t i = 0; i < x.rank; ++i) shp[i] = x.dims[i];
            out.push_back(TensorDesc::make_dense_vec(x.dtype, shp));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_adaln@v2: y = rmsnorm(x, w, eps) * scale + beta (BF16, matches Dory2RMSNorm).
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_adaln"; s.since_version = 2;
        s.min_inputs = 4; s.max_inputs = 4; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"weight", dtype_bit(DType::BF16), false, false},
            {"scale", dtype_bit(DType::BF16), false, false},
            {"beta", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-5}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& sc = c.inputs[2];
            const TensorDesc& b = c.inputs[3];
            if (x.dtype != DType::BF16 || w.dtype != DType::BF16 || sc.dtype != DType::BF16 || b.dtype != DType::BF16) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_adaln@v2: expected BF16 inputs");
            }
            if (x.rank != 2 || w.rank != 1 || sc.rank != 1 || b.rank != 1 ||
                x.dims[1] <= 0 || (x.dims[1] % 8) != 0 ||
                w.dims[0] != x.dims[1] || sc.dims[0] != x.dims[1] || b.dims[0] != x.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_adaln@v2: shape mismatch (D % 8 == 0 required)");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_res_gate@v2: y[m, d] = x[m, d] + h[m, d] * gate[d].
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_res_gate"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"h", dtype_bit(DType::BF16), false, false},
            {"gate", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& h = c.inputs[1];
            const TensorDesc& g = c.inputs[2];
            if (x.dtype != DType::BF16 || h.dtype != DType::BF16 || g.dtype != DType::BF16 ||
                x.rank != 2 || !x.same_shape(h) || g.rank != 1 || g.dims[0] != x.dims[1] || (x.dims[1] % 8) != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_res_gate@v2: expected BF16 x,h[M,D], gate[D], D%8==0");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_mul_vec@v2: y[m, d] = x[m, d] * g[d].
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_mul_vec"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 2; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"g", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& g = c.inputs[1];
            if (x.dtype != DType::BF16 || g.dtype != DType::BF16 ||
                x.rank != 2 || g.rank != 1 || g.dims[0] != x.dims[1] || (x.dims[1] % 8) != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_mul_vec@v2: expected BF16 x[M,D], g[D], D%8==0");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_state_exit@v2: y = state + (exit_gate * sigmoid(proj + bias) * base_alpha) * (x - state).
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_state_exit"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"state", dtype_bit(DType::BF16), false, false},
            {"x", dtype_bit(DType::BF16), false, false},
            {"proj", dtype_bit(DType::BF16), false, false},
            {"bias", dtype_bit(DType::BF16), false, false},
            {"base_alpha", dtype_bit(DType::BF16), false, false},
            {"exit_gate", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& st = c.inputs[0];
            if (st.dtype != DType::BF16 || st.rank != 2 || (st.dims[1] % 8) != 0 ||
                !st.same_shape_and_dtype(c.inputs[1]) || !st.same_shape_and_dtype(c.inputs[2]) ||
                c.inputs[3].dtype != DType::BF16 || c.inputs[3].rank != 1 || c.inputs[3].dims[0] != st.dims[1] ||
                c.inputs[4].dtype != DType::BF16 || c.inputs[4].rank != 1 || c.inputs[4].dims[0] != st.dims[1] ||
                c.inputs[5].dtype != DType::BF16 || c.inputs[5].rank != 1 || c.inputs[5].dims[0] != st.dims[1]) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_state_exit@v2: shape/dtype mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_adaln_adapter@v2: single-launch fused AdaLN + gated low-rank adapter + residual (M=1, D=3072, R=256).
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_adaln_adapter"; s.since_version = 2;
        s.min_inputs = 7; s.max_inputs = 7; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w_norm", dtype_bit(DType::BF16), false, false},
            {"scale", dtype_bit(DType::BF16), false, false},
            {"beta", dtype_bit(DType::BF16), false, false},
            {"w_down", dtype_bit(DType::BF16), false, false},
            {"ad_gate", dtype_bit(DType::BF16), false, false},
            {"w_up", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"eps", AttrKind::F64, false, true, 1e-5}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& wd = c.inputs[4];
            const TensorDesc& wu = c.inputs[6];
            if (x.dtype != DType::BF16 || x.rank != 2 || x.dims[0] != 1 || x.dims[1] != 3072 ||
                c.inputs[1].dtype != DType::BF16 || c.inputs[1].rank != 1 || c.inputs[1].dims[0] != 3072 ||
                c.inputs[2].dtype != DType::BF16 || c.inputs[2].rank != 1 || c.inputs[2].dims[0] != 3072 ||
                c.inputs[3].dtype != DType::BF16 || c.inputs[3].rank != 1 || c.inputs[3].dims[0] != 3072 ||
                wd.dtype != DType::BF16 || wd.rank != 2 || wd.dims[0] != 256 || wd.dims[1] != 3072 ||
                c.inputs[5].dtype != DType::BF16 || c.inputs[5].rank != 1 || c.inputs[5].dims[0] != 256 ||
                wu.dtype != DType::BF16 || wu.rank != 2 || wu.dims[0] != 3072 || wu.dims[1] != 256) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_adaln_adapter@v2: shape/dtype mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_adapter_down@v2: y[m,n] = bf16(bf16(x @ w^T)[m,n] * gate[n]).
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_adapter_down"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w", dtype_bit(DType::BF16), false, false},
            {"gate", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"trans_b", AttrKind::Bool, false, true, true}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& g = c.inputs[2];
            if (x.dtype != DType::BF16 || w.dtype != DType::BF16 || g.dtype != DType::BF16 ||
                x.rank != 2 || w.rank != 2 || g.rank != 1 ||
                x.dims[1] != w.dims[1] || g.dims[0] != w.dims[0] || x.dims[0] <= 0) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_adapter_down@v2: shape/dtype mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[1].dims[0]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.dory2_adapter_up@v2: y[m,n] = bf16(res[m,n] + bf16(x @ w^T)[m,n]).
    {
        OpSchema s;
        s.domain = "core"; s.name = "dory2_adapter_up"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w", dtype_bit(DType::BF16), false, false},
            {"res", dtype_bit(DType::BF16), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {{"trans_b", AttrKind::Bool, false, true, true}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& r = c.inputs[2];
            if (x.dtype != DType::BF16 || w.dtype != DType::BF16 || r.dtype != DType::BF16 ||
                x.rank != 2 || w.rank != 2 || r.rank != 2 ||
                x.dims[1] != w.dims[1] || x.dims[0] != r.dims[0] || w.dims[0] != r.dims[1] || x.dims[0] <= 0) {
                return Status::error(StatusCode::VerifyFailed, "core.dory2_adapter_up@v2: shape/dtype mismatch");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[1].dims[0]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    //   core.relu2_rwht_quant_a8@v2: fused 1-pass relu(x)^2 -> RWHT-128 -> INT8x4 + FP32 scale (K=12288).
    {
        OpSchema s;
        s.domain = "core"; s.name = "relu2_rwht_quant_a8"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 1; s.min_outputs = 2; s.max_outputs = 2;
        s.inputs = {{"x", dtype_bit(DType::BF16), false, false}};
        s.outputs = {
            {"x_q", dtype_bit(DType::INT32), false, false},
            {"x_scale", dtype_bit(DType::FP32), false, false},
        };
        s.attrs = {
            {"rot_block", AttrKind::I64, false, true, int64_t{0}},
            {"rot_seed", AttrKind::I64, false, true, int64_t{1337}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            if (x.rank != 2 || x.dtype != DType::BF16 || x.layout != LayoutKind::DenseContiguous ||
                x.dims[0] <= 0 || x.dims[1] != 12288) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.relu2_rwht_quant_a8@v2: x [M, 12288] BF16 required");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 0);
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.relu2_rwht_quant_a8@v2: rot_block must be 0 or 128");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            const int64_t M = c.inputs[0].dims[0];
            out.push_back(TensorDesc::make_dense(DType::INT32, {M, 12288 / 4}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {M, 1}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    // Additive v2 ops for LLOYD3NZ (3-bit sign-magnitude Lloyd-Max, g32/g64, optional smooth + RWHT-128).
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_act_prep"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 2; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"smooth", dtype_bit(DType::FP16), true, false},
        };
        s.outputs = {{"x_prep", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"rot_block", AttrKind::I64, false, true, int64_t{128}},
            {"rot_seed", AttrKind::I64, false, true, int64_t{1337}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            if (x.rank != 2 || x.dtype != DType::BF16 || x.layout != LayoutKind::DenseContiguous ||
                x.dims[0] <= 0 || x.dims[1] <= 0 || (x.dims[1] % 32) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_prep@v2: x must be BF16 [M, K] with K % 32 == 0");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 128);
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_prep@v2: rot_block must be 0 or 128");
            }
            if (rb == 128 && (x.dims[1] % 128) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_prep@v2: rot_block=128 requires K % 128 == 0");
            }
            if (c.inputs.size() == 2) {
                const TensorDesc& d = c.inputs[1];
                if (d.rank != 1 || d.dtype != DType::FP16 || d.dims[0] != x.dims[1]) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "core.lloyd3nz_act_prep@v2: smooth must be FP16 [K]");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "linear_lloyd3nz"; s.since_version = 2;
        s.min_inputs = 4; s.max_inputs = 4; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x_prep", dtype_bit(DType::BF16), false, false},
            {"w", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& w = c.inputs[1];
            const TensorDesc& ws = c.inputs[2];
            const TensorDesc& cb = c.inputs[3];
            const int64_t g = c.attrs.get_i64("group_size", 32);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz@v2: group_size must be 32 or 64");
            }
            if (x.rank != 2 || x.dtype != DType::BF16 || x.dims[0] <= 0 || x.dims[1] <= 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz@v2: x_prep must be BF16 [M, K]");
            }
            if (w.rank != 2 || w.dtype != DType::LLOYD3NZ || w.layout != LayoutKind::PackedLloyd3NZK ||
                w.dims[0] <= 0 || w.dims[1] != x.dims[1] || (w.dims[1] % g) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz@v2: w must be LLOYD3NZ [N, K] with K % group_size == 0");
            }
            if (ws.rank != 2 || ws.dtype != DType::FP8_E4M3 || ws.layout != LayoutKind::DenseContiguous ||
                ws.dims[0] != w.dims[0] || ws.dims[1] != (w.dims[1] / g)) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz@v2: ws must be FP8_E4M3 [N, K/group_size]");
            }
            if (cb.rank != 1 || cb.dtype != DType::FP32 || cb.dims[0] != 4) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz@v2: cb must be FP32 [4]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[1].dims[0]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_act_quant"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 2; s.min_outputs = 2; s.max_outputs = 2;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"smooth", dtype_bit(DType::FP16), true, false},
        };
        s.outputs = {
            {"xq", dtype_bit(DType::INT8), false, false},
            {"xs", dtype_bit(DType::FP32), false, false},
        };
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
            {"rot_block", AttrKind::I64, false, true, int64_t{128}},
            {"rot_seed", AttrKind::I64, false, true, int64_t{1337}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const int64_t g = c.attrs.get_i64("group_size", 32);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_quant@v2: group_size must be 32 or 64");
            }
            if (x.rank != 2 || x.dtype != DType::BF16 || x.layout != LayoutKind::DenseContiguous ||
                x.dims[0] <= 0 || x.dims[1] <= 0 || (x.dims[1] % 128) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_quant@v2: x must be BF16 [M, K] with K % 128 == 0");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 128);
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_quant@v2: rot_block must be 0 or 128");
            }
            if (c.inputs.size() == 2) {
                const TensorDesc& d = c.inputs[1];
                if (d.rank != 1 || d.dtype != DType::FP16 || d.dims[0] != x.dims[1]) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "core.lloyd3nz_act_quant@v2: smooth must be FP16 [K]");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            const int64_t M = c.inputs[0].dims[0];
            const int64_t K = c.inputs[0].dims[1];
            const int64_t g = c.attrs.get_i64("group_size", 32);
            const int64_t m_pad = ((M + 127) / 128) * 128;
            out.push_back(TensorDesc::make_dense(DType::INT8, {M, K}));
            out.push_back(TensorDesc::make_dense(DType::FP32, {K / g, m_pad}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "linear_lloyd3nz_i8"; s.since_version = 2;
        s.min_inputs = 5; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"xq", dtype_bit(DType::INT8), false, false},
            {"xs", dtype_bit(DType::FP32), false, false},
            {"w", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& xq = c.inputs[0];
            const TensorDesc& xs = c.inputs[1];
            const TensorDesc& w = c.inputs[2];
            const TensorDesc& ws = c.inputs[3];
            const TensorDesc& cb = c.inputs[4];
            const int64_t g = c.attrs.get_i64("group_size", 32);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8@v2: group_size must be 32 or 64");
            }
            if (xq.rank != 2 || xq.dtype != DType::INT8 || xq.layout != LayoutKind::DenseContiguous ||
                xq.dims[0] <= 0 || xq.dims[1] <= 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8@v2: xq must be INT8 [M, K]");
            }
            const int64_t M = xq.dims[0];
            const int64_t K = xq.dims[1];
            const int64_t m_pad = ((M + 127) / 128) * 128;
            if ((K % g) != 0 || xs.rank != 2 || xs.dtype != DType::FP32 ||
                xs.layout != LayoutKind::DenseContiguous ||
                xs.dims[0] != (K / g) || xs.dims[1] != m_pad) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8@v2: xs must be FP32 [K/group_size, ceil128(M)]");
            }
            if (w.rank != 2 || w.dtype != DType::LLOYD3NZ || w.layout != LayoutKind::PackedLloyd3NZK ||
                w.dims[0] <= 0 || w.dims[1] != K) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8@v2: w must be LLOYD3NZ [N, K]");
            }
            if (ws.rank != 2 || ws.dtype != DType::FP8_E4M3 || ws.layout != LayoutKind::DenseContiguous ||
                ws.dims[0] != w.dims[0] || ws.dims[1] != (K / g)) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8@v2: ws must be FP8_E4M3 [N, K/group_size]");
            }
            if (cb.rank != 1 || cb.dtype != DType::FP32 || cb.dims[0] != 4) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8@v2: cb must be FP32 [4]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[2].dims[0]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_xs_row_max"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 1; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {{"xs", dtype_bit(DType::FP32), false, false}};
        s.outputs = {{"xsr", dtype_bit(DType::FP32), false, false}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& xs = c.inputs[0];
            if (xs.rank != 2 || xs.dtype != DType::FP32 ||
                xs.layout != LayoutKind::DenseContiguous || xs.dims[0] <= 0 || xs.dims[1] <= 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_xs_row_max@v2: xs must be FP32 [G, M_pad]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::FP32, {1, c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_act_rescale_row"; s.since_version = 2;
        s.min_inputs = 3; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"xq", dtype_bit(DType::INT8), false, false},
            {"xs", dtype_bit(DType::FP32), false, false},
            {"xsr", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"xqr", dtype_bit(DType::INT8), false, false}};
        s.attrs = {{"group_size", AttrKind::I64, false, true, int64_t{32}}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& xq = c.inputs[0];
            const TensorDesc& xs = c.inputs[1];
            const TensorDesc& xsr = c.inputs[2];
            const int64_t g = c.attrs.get_i64("group_size", 32);
            const int64_t m_pad = ((xq.dims[0] + 127) / 128) * 128;
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_rescale_row@v2: group_size must be 32 or 64");
            }
            if (xq.rank != 2 || xq.dtype != DType::INT8 || xq.dims[0] <= 0 ||
                xq.dims[1] <= 0 || (xq.dims[1] % g) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_rescale_row@v2: xq must be INT8 [M, K]");
            }
            if (xs.rank != 2 || xs.dtype != DType::FP32 ||
                xs.dims[0] != (xq.dims[1] / g) || xs.dims[1] != m_pad) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_rescale_row@v2: xs must be FP32 [K/group_size, ceil128(M)]");
            }
            if (xsr.rank != 2 || xsr.dtype != DType::FP32 || xsr.dims[0] != 1 || xsr.dims[1] != m_pad) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_act_rescale_row@v2: xsr must be FP32 [1, ceil128(M)]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::INT8, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "linear_lloyd3nz_i8_row"; s.since_version = 2;
        s.min_inputs = 6; s.max_inputs = 6; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"xq", dtype_bit(DType::INT8), false, false},
            {"xs", dtype_bit(DType::FP32), false, false},
            {"xsr", dtype_bit(DType::FP32), false, false},
            {"w", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"y", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& xq = c.inputs[0];
            const TensorDesc& xs = c.inputs[1];
            const TensorDesc& xsr = c.inputs[2];
            const TensorDesc& w = c.inputs[3];
            const TensorDesc& ws = c.inputs[4];
            const TensorDesc& cb = c.inputs[5];
            const int64_t g = c.attrs.get_i64("group_size", 32);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8_row@v2: group_size must be 32 or 64");
            }
            if (xq.rank != 2 || xq.dtype != DType::INT8 || xq.layout != LayoutKind::DenseContiguous ||
                xq.dims[0] <= 0 || xq.dims[1] <= 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8_row@v2: xq must be INT8 [M, K]");
            }
            const int64_t M = xq.dims[0];
            const int64_t K = xq.dims[1];
            const int64_t m_pad = ((M + 127) / 128) * 128;
            if ((K % g) != 0 || xs.rank != 2 || xs.dtype != DType::FP32 ||
                xs.layout != LayoutKind::DenseContiguous ||
                xs.dims[0] != (K / g) || xs.dims[1] != m_pad) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8_row@v2: xs must be FP32 [K/group_size, ceil128(M)]");
            }
            if (xsr.rank != 2 || xsr.dtype != DType::FP32 ||
                xsr.layout != LayoutKind::DenseContiguous ||
                xsr.dims[0] != 1 || xsr.dims[1] != m_pad) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8_row@v2: xsr must be FP32 [1, ceil128(M)]");
            }
            if (w.rank != 2 || w.dtype != DType::LLOYD3NZ || w.layout != LayoutKind::PackedLloyd3NZK ||
                w.dims[0] <= 0 || w.dims[1] != K) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8_row@v2: w must be LLOYD3NZ [N, K]");
            }
            if (ws.rank != 2 || ws.dtype != DType::FP8_E4M3 || ws.layout != LayoutKind::DenseContiguous ||
                ws.dims[0] != w.dims[0] || ws.dims[1] != (K / g)) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8_row@v2: ws must be FP8_E4M3 [N, K/group_size]");
            }
            if (cb.rank != 1 || cb.dtype != DType::FP32 || cb.dims[0] != 4) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.linear_lloyd3nz_i8_row@v2: cb must be FP32 [4]");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[3].dims[0]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_rmsnorm_act_prep"; s.since_version = 2;
        s.min_inputs = 2; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"w_norm", dtype_bit(DType::BF16), false, false},
            {"smooth", dtype_bit(DType::FP16), true, false},
        };
        s.outputs = {{"x_prep", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"eps", AttrKind::F64, false, true, 1e-6},
            {"rot_block", AttrKind::I64, false, true, int64_t{128}},
            {"rot_seed", AttrKind::I64, false, true, int64_t{1337}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& wn = c.inputs[1];
            if (x.rank != 2 || x.dtype != DType::BF16 || wn.rank != 1 || wn.dtype != DType::BF16 ||
                x.dims[0] <= 0 || x.dims[1] <= 0 || wn.dims[0] != x.dims[1] || (x.dims[1] % 32) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_rmsnorm_act_prep@v2: expected BF16 x[M,K], w_norm[K] with K%32==0");
            }
            const int64_t rb = c.attrs.get_i64("rot_block", 128);
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_rmsnorm_act_prep@v2: rot_block must be 0 or 128");
            }
            if (rb == 128 && (x.dims[1] % 128) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "core.lloyd3nz_rmsnorm_act_prep@v2: rot_block=128 requires K%128==0");
            }
            if (c.inputs.size() == 3) {
                const TensorDesc& d = c.inputs[2];
                if (d.rank != 1 || d.dtype != DType::FP16 || d.dims[0] != x.dims[1]) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "core.lloyd3nz_rmsnorm_act_prep@v2: smooth must be FP16[K]");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[0].dims[0], c.inputs[0].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_qkv"; s.since_version = 2;
        s.min_inputs = 10; s.max_inputs = 12; s.min_outputs = 3; s.max_outputs = 3;
        s.inputs = {
            {"x_prep", dtype_bit(DType::BF16), false, false},
            {"wq", dtype_bit(DType::LLOYD3NZ), false, false},
            {"wsq", dtype_bit(DType::FP8_E4M3), false, false},
            {"cbq", dtype_bit(DType::FP32), false, false},
            {"wk", dtype_bit(DType::LLOYD3NZ), false, false},
            {"wsk", dtype_bit(DType::FP8_E4M3), false, false},
            {"cbk", dtype_bit(DType::FP32), false, false},
            {"wv", dtype_bit(DType::LLOYD3NZ), false, false},
            {"wsv", dtype_bit(DType::FP8_E4M3), false, false},
            {"cbv", dtype_bit(DType::FP32), false, false},
            {"xk_prep", dtype_bit(DType::BF16), true, false},
            {"xv_prep", dtype_bit(DType::BF16), true, false},
        };
        s.outputs = {
            {"yq", dtype_bit(DType::BF16), false, false},
            {"yk", dtype_bit(DType::BF16), false, false},
            {"yv", dtype_bit(DType::BF16), false, false},
        };
        s.attrs = {{"group_size", AttrKind::I64, false, true, int64_t{32}}};
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const int64_t g = c.attrs.get_i64("group_size", 32);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_qkv@v2: group_size must be 32 or 64");
            }
            const TensorDesc& x = c.inputs[0];
            if (x.rank != 2 || x.dtype != DType::BF16 || x.dims[0] <= 0 || x.dims[1] <= 0 || (x.dims[1] % g) != 0) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_qkv@v2: invalid x_prep");
            }
            if (c.inputs.size() != 10 && c.inputs.size() != 12) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_qkv@v2: expected 10 or 12 inputs");
            }
            if (c.inputs.size() == 12) {
                for (size_t xi = 10; xi < 12; ++xi) {
                    const TensorDesc& xe = c.inputs[xi];
                    if (xe.rank != 2 || xe.dtype != DType::BF16 || xe.dims[0] != x.dims[0] || xe.dims[1] != x.dims[1]) {
                        return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_qkv@v2: extra x_prep must match x_prep shape");
                    }
                }
            }
            const int64_t K = x.dims[1];
            for (size_t t = 0; t < 3; ++t) {
                const TensorDesc& w = c.inputs[1 + t * 3];
                const TensorDesc& ws = c.inputs[2 + t * 3];
                const TensorDesc& cb = c.inputs[3 + t * 3];
                if (w.rank != 2 || w.dtype != DType::LLOYD3NZ || w.dims[0] <= 0 || w.dims[1] != K ||
                    ws.rank != 2 || ws.dtype != DType::FP8_E4M3 || ws.dims[0] != w.dims[0] || ws.dims[1] != K / g ||
                    cb.rank != 1 || cb.dtype != DType::FP32 || cb.dims[0] != 4) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_qkv@v2: invalid Q/K/V weight bundle");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            const int64_t M = c.inputs[0].dims[0];
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[1].dims[0]}));
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[4].dims[0]}));
            out.push_back(TensorDesc::make_dense(DType::BF16, {M, c.inputs[7].dims[0]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_moe_act_prep"; s.since_version = 2;
        s.min_inputs = 1; s.max_inputs = 3; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x", dtype_bit(DType::BF16), false, false},
            {"smooth", dtype_bit(DType::FP16), true, false},
            {"topk_ids", dtype_bit(DType::INT32), true, false},
        };
        s.outputs = {{"x_prep", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"rot_block", AttrKind::I64, false, true, int64_t{128}},
            {"rot_seed", AttrKind::I64, false, true, int64_t{1337}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const TensorDesc& x = c.inputs[0];
            if ((x.rank != 2 && x.rank != 3) || x.dtype != DType::BF16) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_act_prep@v2: x must be rank 2/3 BF16");
            }
            const int64_t K = x.dims[x.rank - 1];
            const int64_t rb = c.attrs.get_i64("rot_block", 128);
            if ((rb != 0 && rb != 128) || (K % 32) != 0 || (rb == 128 && (K % 128) != 0)) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_act_prep@v2: invalid K/rot_block");
            }
            if (c.inputs.size() >= 2) {
                const TensorDesc& d = c.inputs[1];
                if (d.dtype != DType::FP16 || d.dims[d.rank - 1] != K) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_act_prep@v2: smooth must be FP16 ending in K");
                }
                if (d.rank == 2) {
                    if (c.inputs.size() != 3 || c.inputs[2].dtype != DType::INT32) {
                        return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_act_prep@v2: per-expert smooth requires topk_ids INT32");
                    }
                } else if (d.rank != 1) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_act_prep@v2: smooth must be rank 1 or 2");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            const TensorDesc& x = c.inputs[0];
            std::vector<int64_t> sh(x.dims.begin(), x.dims.begin() + x.rank);
            out.push_back(TensorDesc::make_dense_vec(DType::BF16, sh));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_moe_w13_silu"; s.since_version = 2;
        s.min_inputs = 8; s.max_inputs = 8; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x_prep", dtype_bit(DType::BF16), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"w1", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws1", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb1", dtype_bit(DType::FP32), false, false},
            {"w3", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws3", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb3", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"mid", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
            {"per_slot", AttrKind::Bool, false, true, false},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const int64_t g = c.attrs.get_i64("group_size", 32);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu@v2: group_size must be 32 or 64");
            }
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& ids = c.inputs[1];
            const TensorDesc& w1 = c.inputs[2];
            const TensorDesc& ws1 = c.inputs[3];
            const TensorDesc& cb1 = c.inputs[4];
            const TensorDesc& w3 = c.inputs[5];
            const TensorDesc& ws3 = c.inputs[6];
            const TensorDesc& cb3 = c.inputs[7];
            if (x.dtype != DType::BF16 || (x.rank != 2 && x.rank != 3) || ids.dtype != DType::INT32 || ids.rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu@v2: invalid x/topk_ids");
            }
            const int64_t H = x.dims[x.rank - 1];
            if (w1.rank != 3 || w3.rank != 3 || !w1.same_shape(w3) || w1.dims[2] != H || (H % g) != 0 ||
                ws1.rank != 3 || ws3.rank != 3 || ws1.dims[0] != w1.dims[0] || ws1.dims[1] != w1.dims[1] ||
                ws1.dims[2] != H / g || !ws1.same_shape(ws3) ||
                cb1.rank != 2 || cb3.rank != 2 || cb1.dims[0] != w1.dims[0] || cb1.dims[1] != 4 || !cb1.same_shape(cb3)) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu@v2: invalid W1/W3 bundle");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[1].dims[0], c.inputs[1].dims[1], c.inputs[2].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_moe_w13_silu_prep"; s.since_version = 2;
        s.min_inputs = 8; s.max_inputs = 9; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x_prep", dtype_bit(DType::BF16), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"w1", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws1", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb1", dtype_bit(DType::FP32), false, false},
            {"w3", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws3", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb3", dtype_bit(DType::FP32), false, false},
            {"d2", dtype_bit(DType::FP16), true, false},
        };
        s.outputs = {{"mid_prep", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
            {"per_slot", AttrKind::Bool, false, true, false},
            {"rot_block", AttrKind::I64, false, true, int64_t{128}},
            {"rot_seed", AttrKind::I64, false, true, int64_t{1337}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const int64_t g = c.attrs.get_i64("group_size", 32);
            const int64_t rb = c.attrs.get_i64("rot_block", 128);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep@v2: group_size must be 32 or 64");
            }
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep@v2: rot_block must be 0 or 128");
            }
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& ids = c.inputs[1];
            const TensorDesc& w1 = c.inputs[2];
            const TensorDesc& ws1 = c.inputs[3];
            const TensorDesc& cb1 = c.inputs[4];
            const TensorDesc& w3 = c.inputs[5];
            const TensorDesc& ws3 = c.inputs[6];
            const TensorDesc& cb3 = c.inputs[7];
            if (x.dtype != DType::BF16 || (x.rank != 2 && x.rank != 3) || ids.dtype != DType::INT32 || ids.rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep@v2: invalid x/topk_ids");
            }
            const int64_t H = x.dims[x.rank - 1];
            const int64_t I = w1.dims[1];
            if (w1.rank != 3 || w3.rank != 3 || !w1.same_shape(w3) || w1.dims[2] != H || (H % g) != 0 ||
                (rb == 128 && (I % 128) != 0) ||
                ws1.rank != 3 || ws3.rank != 3 || ws1.dims[0] != w1.dims[0] || ws1.dims[1] != I ||
                ws1.dims[2] != H / g || !ws1.same_shape(ws3) ||
                cb1.rank != 2 || cb3.rank != 2 || cb1.dims[0] != w1.dims[0] || cb1.dims[1] != 4 || !cb1.same_shape(cb3)) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep@v2: invalid W1/W3 bundle");
            }
            if (c.inputs.size() == 9) {
                const TensorDesc& d2 = c.inputs[8];
                if (d2.dtype != DType::FP16 ||
                    !((d2.rank == 1 && d2.dims[0] == I) ||
                      (d2.rank == 2 && d2.dims[0] == w1.dims[0] && d2.dims[1] == I))) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep@v2: d2 must be FP16[I] or FP16[E,I]");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[1].dims[0], c.inputs[1].dims[1], c.inputs[2].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_moe_w2"; s.since_version = 2;
        s.min_inputs = 5; s.max_inputs = 5; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x_prep", dtype_bit(DType::BF16), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"w2", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws2", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb2", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"part", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
            {"per_slot", AttrKind::Bool, false, true, true},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const int64_t g = c.attrs.get_i64("group_size", 32);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2@v2: group_size must be 32 or 64");
            }
            const bool per_slot = c.attrs.get_bool("per_slot", true);
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& ids = c.inputs[1];
            const TensorDesc& w2 = c.inputs[2];
            const TensorDesc& ws2 = c.inputs[3];
            const TensorDesc& cb2 = c.inputs[4];
            if (x.dtype != DType::BF16 || ids.dtype != DType::INT32 || ids.rank != 2) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2@v2: invalid x/topk_ids");
            }
            if (per_slot) {
                if (x.rank != 3 || x.dims[0] != ids.dims[0] || x.dims[1] != ids.dims[1]) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2@v2: per_slot x must be [M, top_k, K]");
                }
            } else {
                if (x.rank != 2 || x.dims[0] != ids.dims[0]) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2@v2: shared x must be [M, K]");
                }
            }
            const int64_t I = x.dims[x.rank - 1];
            if (w2.rank != 3 || w2.dims[2] != I || (I % g) != 0 ||
                ws2.rank != 3 || ws2.dims[0] != w2.dims[0] || ws2.dims[1] != w2.dims[1] || ws2.dims[2] != I / g ||
                cb2.rank != 2 || cb2.dims[0] != w2.dims[0] || cb2.dims[1] != 4) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2@v2: invalid W2 bundle");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[1].dims[0], c.inputs[1].dims[1], c.inputs[2].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_moe_w13_silu_prep_grouped"; s.since_version = 2;
        s.min_inputs = 10; s.max_inputs = 11; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x_prep", dtype_bit(DType::BF16), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"sorted_slot", dtype_bit(DType::INT32), false, false},
            {"expert_offsets", dtype_bit(DType::INT32), false, false},
            {"w1", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws1", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb1", dtype_bit(DType::FP32), false, false},
            {"w3", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws3", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb3", dtype_bit(DType::FP32), false, false},
            {"d2", dtype_bit(DType::FP16), true, false},
        };
        s.outputs = {{"mid_prep", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
            {"per_slot", AttrKind::Bool, false, true, false},
            {"rot_block", AttrKind::I64, false, true, int64_t{128}},
            {"rot_seed", AttrKind::I64, false, true, int64_t{1337}},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const int64_t g = c.attrs.get_i64("group_size", 32);
            const int64_t rb = c.attrs.get_i64("rot_block", 128);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep_grouped@v2: group_size must be 32 or 64");
            }
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep_grouped@v2: rot_block must be 0 or 128");
            }
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& ids = c.inputs[1];
            const TensorDesc& srt = c.inputs[2];
            const TensorDesc& off = c.inputs[3];
            const TensorDesc& w1 = c.inputs[4];
            const TensorDesc& ws1 = c.inputs[5];
            const TensorDesc& cb1 = c.inputs[6];
            const TensorDesc& w3 = c.inputs[7];
            const TensorDesc& ws3 = c.inputs[8];
            const TensorDesc& cb3 = c.inputs[9];
            if (x.dtype != DType::BF16 || (x.rank != 2 && x.rank != 3) || ids.dtype != DType::INT32 || ids.rank != 2 ||
                ids.dims[0] <= 0 || ids.dims[1] <= 0 ||
                srt.dtype != DType::INT32 || srt.rank != 1 || srt.dims[0] != ids.dims[0] * ids.dims[1] ||
                off.dtype != DType::INT32 || off.rank != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep_grouped@v2: invalid x/topk_ids/sorted_slot/expert_offsets");
            }
            const int64_t H = x.dims[x.rank - 1];
            const int64_t I = w1.dims[1];
            if (w1.rank != 3 || w3.rank != 3 || !w1.same_shape(w3) || w1.dims[2] != H || (H % g) != 0 ||
                w1.dims[1] <= 0 || (I % 128) != 0 || (H % 32) != 0 ||
                (rb == 128 && (I % 128) != 0) ||
                off.dims[0] != w1.dims[0] + 1 ||
                ws1.rank != 3 || ws3.rank != 3 || ws1.dims[0] != w1.dims[0] || ws1.dims[1] != I ||
                ws1.dims[2] != H / g || !ws1.same_shape(ws3) ||
                cb1.rank != 2 || cb3.rank != 2 || cb1.dims[0] != w1.dims[0] || cb1.dims[1] != 4 || !cb1.same_shape(cb3)) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep_grouped@v2: invalid W1/W3 bundle");
            }
            if (c.inputs.size() == 11) {
                const TensorDesc& d2 = c.inputs[10];
                if (d2.dtype != DType::FP16 ||
                    !((d2.rank == 1 && d2.dims[0] == I) ||
                      (d2.rank == 2 && d2.dims[0] == w1.dims[0] && d2.dims[1] == I))) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w13_silu_prep_grouped@v2: d2 must be FP16[I] or FP16[E,I]");
                }
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[1].dims[0], c.inputs[1].dims[1], c.inputs[4].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }
    {
        OpSchema s;
        s.domain = "core"; s.name = "lloyd3nz_moe_w2_grouped"; s.since_version = 2;
        s.min_inputs = 7; s.max_inputs = 7; s.min_outputs = 1; s.max_outputs = 1;
        s.inputs = {
            {"x_prep", dtype_bit(DType::BF16), false, false},
            {"topk_ids", dtype_bit(DType::INT32), false, false},
            {"sorted_slot", dtype_bit(DType::INT32), false, false},
            {"expert_offsets", dtype_bit(DType::INT32), false, false},
            {"w2", dtype_bit(DType::LLOYD3NZ), false, false},
            {"ws2", dtype_bit(DType::FP8_E4M3), false, false},
            {"cb2", dtype_bit(DType::FP32), false, false},
        };
        s.outputs = {{"part", dtype_bit(DType::BF16), false, false}};
        s.attrs = {
            {"group_size", AttrKind::I64, false, true, int64_t{32}},
            {"per_slot", AttrKind::Bool, false, true, true},
        };
        s.flags = OpFlags::Pure | OpFlags::HipGraphSafe;
        s.verify = [](const OpCallView& c) -> Status {
            const int64_t g = c.attrs.get_i64("group_size", 32);
            if (g != 32 && g != 64) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2_grouped@v2: group_size must be 32 or 64");
            }
            const bool per_slot = c.attrs.get_bool("per_slot", true);
            const TensorDesc& x = c.inputs[0];
            const TensorDesc& ids = c.inputs[1];
            const TensorDesc& srt = c.inputs[2];
            const TensorDesc& off = c.inputs[3];
            const TensorDesc& w2 = c.inputs[4];
            const TensorDesc& ws2 = c.inputs[5];
            const TensorDesc& cb2 = c.inputs[6];
            if (x.dtype != DType::BF16 || ids.dtype != DType::INT32 || ids.rank != 2 ||
                ids.dims[0] <= 0 || ids.dims[1] <= 0 ||
                srt.dtype != DType::INT32 || srt.rank != 1 || srt.dims[0] != ids.dims[0] * ids.dims[1] ||
                off.dtype != DType::INT32 || off.rank != 1) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2_grouped@v2: invalid x/topk_ids/sorted_slot/expert_offsets");
            }
            if (per_slot) {
                if (x.rank != 3 || x.dims[0] != ids.dims[0] || x.dims[1] != ids.dims[1]) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2_grouped@v2: per_slot x must be [M, top_k, K]");
                }
            } else {
                if (x.rank != 2 || x.dims[0] != ids.dims[0]) {
                    return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2_grouped@v2: shared x must be [M, K]");
                }
            }
            const int64_t I = x.dims[x.rank - 1];
            if (w2.rank != 3 || w2.dims[2] != I || (I % g) != 0 || (I % 128) != 0 || w2.dims[1] <= 0 ||
                (w2.dims[1] % 128) != 0 || off.dims[0] != w2.dims[0] + 1 ||
                ws2.rank != 3 || ws2.dims[0] != w2.dims[0] || ws2.dims[1] != w2.dims[1] || ws2.dims[2] != I / g ||
                cb2.rank != 2 || cb2.dims[0] != w2.dims[0] || cb2.dims[1] != 4) {
                return Status::error(StatusCode::VerifyFailed, "core.lloyd3nz_moe_w2_grouped@v2: invalid W2 bundle");
            }
            return Status::ok();
        };
        s.infer_outputs = [](const OpCallView& c, std::vector<TensorDesc>& out) {
            out.clear();
            out.push_back(TensorDesc::make_dense(DType::BF16, {c.inputs[1].dims[0], c.inputs[1].dims[1], c.inputs[4].dims[1]}));
            return Status::ok();
        };
        if (Status st = registry.register_op(std::move(s)); !st) return st;
    }

    return registry.register_op(std::move(mred));
}

} // namespace loom
