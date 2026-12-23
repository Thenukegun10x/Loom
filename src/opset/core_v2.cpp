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
    if (Status st = registry.register_op(std::move(sdpa8)); !st) return st;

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
    return registry.register_op(std::move(guq));
}

} // namespace loom
