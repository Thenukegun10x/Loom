#include "loom/lfm3_vision.hpp"

#include <cmath>
#include <cstring>

namespace loom {

namespace {

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

} // namespace

Status Lfm3VisionConfig::from_loom(const LoomContainer& vloom, Lfm3VisionConfig& out) {
    out = Lfm3VisionConfig{};
    const auto& m = vloom.meta();
    auto get_i = [&](const char* k, int64_t def) -> int64_t {
        auto it = m.find(k);
        if (it == m.end()) return def;
        if (it->second.type == LoomMetaType::I64) return std::get<int64_t>(it->second.scalar);
        if (it->second.type == LoomMetaType::U64) return static_cast<int64_t>(std::get<uint64_t>(it->second.scalar));
        return def;
    };
    auto get_f = [&](const char* k, double def) -> double {
        auto it = m.find(k);
        if (it == m.end()) return def;
        if (it->second.type == LoomMetaType::F64) return std::get<double>(it->second.scalar);
        if (it->second.type == LoomMetaType::I64) return static_cast<double>(std::get<int64_t>(it->second.scalar));
        if (it->second.type == LoomMetaType::U64) return static_cast<double>(std::get<uint64_t>(it->second.scalar));
        return def;
    };
    out.hidden_size = get_i("vision.hidden_size", 1024);
    out.intermediate_size = get_i("vision.intermediate_size", 2560);
    out.num_hidden_layers = get_i("vision.num_hidden_layers", 14);
    out.num_attention_heads = get_i("vision.num_attention_heads", 16);
    out.num_key_value_heads = get_i("vision.num_key_value_heads", 8);
    out.in_channels = get_i("vision.in_channels", 3);
    out.patch_size = get_i("vision.patch_size", 16);
    out.temporal_patch_size = get_i("vision.temporal_patch_size", 2);
    out.spatial_merge_size = get_i("vision.spatial_merge_size", 2);
    out.downsample_factor = get_i("vision.downsample_factor", 2);
    out.projector_hidden_size = get_i("vision.projector_hidden_size", 4096);
    out.norm_eps = get_f("vision.norm_eps", 1e-5);
    out.projector_layer_norm_eps = get_f("vision.projector_layer_norm_eps", 1e-6);
    out.rope_theta = get_f("vision.rope_theta", 1000000.0);

    out.layer_is_attn.assign(static_cast<size_t>(out.num_hidden_layers), 0u);
    if (auto it = m.find("vision.layer_types"); it != m.end() && it->second.type == LoomMetaType::Array) {
        const auto& arr = it->second.array;
        for (size_t i = 0; i < arr.size() && i < out.layer_is_attn.size(); ++i) {
            if (arr[i].type == LoomMetaType::String && std::get<std::string>(arr[i].scalar) == "full_attention") {
                out.layer_is_attn[i] = 1u;
            }
        }
    } else {
        for (int64_t i = 0; i < out.num_hidden_layers; ++i) {
            if (i == 2 || i == 4 || i == 6 || i == 8 || i == 10 || i == 12) {
                out.layer_is_attn[static_cast<size_t>(i)] = 1u;
            }
        }
    }

    if (const WeightTensor* l2 = vloom.find("model.multi_modal_projector.linear_2.weight");
        l2 && l2->desc.rank == 2) {
        out.text_hidden_size = l2->desc.dims[0];
    }
    return Status::ok();
}

void build_lfm3_vision_axial_rope_bf16(
    int H, int W, int merge, int head_dim, double rope_theta,
    std::vector<uint16_t>& out_cos, std::vector<uint16_t>& out_sin) {
    const int N = H * W;
    const int half_d = head_dim / 2;     // 32 for head_dim=64
    const int quarter_d = head_dim / 4;  // 16 for head_dim=64
    out_cos.assign(static_cast<size_t>(N) * static_cast<size_t>(half_d), 0u);
    out_sin.assign(static_cast<size_t>(N) * static_cast<size_t>(half_d), 0u);

    std::vector<double> inv_freq(static_cast<size_t>(quarter_d));
    const double spatial_dim = static_cast<double>(half_d);
    for (int i = 0; i < quarter_d; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            1.0 / std::pow(rope_theta, static_cast<double>(2 * i) / spatial_dim);
    }

    const int mm = merge * merge;
    const int wm = W / merge;
    for (int tok = 0; tok < N; ++tok) {
        const int mh_w = tok / mm;
        const int rem = tok - mh_w * mm;
        const int sh = rem / merge;
        const int sw = rem - sh * merge;
        const int mh = mh_w / wm;
        const int mw = mh_w - mh * wm;
        const double py = static_cast<double>(mh * merge + sh);
        const double px = static_cast<double>(mw * merge + sw);

        const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(half_d);
        for (int i = 0; i < quarter_d; ++i) {
            const double ah = py * inv_freq[static_cast<size_t>(i)];
            const double aw = px * inv_freq[static_cast<size_t>(i)];
            out_cos[base + static_cast<size_t>(i)] = f32_to_bf16_rn(static_cast<float>(std::cos(ah)));
            out_sin[base + static_cast<size_t>(i)] = f32_to_bf16_rn(static_cast<float>(std::sin(ah)));
            out_cos[base + static_cast<size_t>(quarter_d + i)] = f32_to_bf16_rn(static_cast<float>(std::cos(aw)));
            out_sin[base + static_cast<size_t>(quarter_d + i)] = f32_to_bf16_rn(static_cast<float>(std::sin(aw)));
        }
    }
}

Status build_lfm3_vision_graph(
    const OpsetRegistry& opset,
    const Lfm3VisionConfig& vcfg,
    const WeightStore& weights,
    const LoomContainer* vloom,
    int H, int W,
    void* d_pixels, void* d_pos_ids, void* d_cos, void* d_sin,
    Graph& out_graph, std::vector<VisionInputBind>& out_binds) {
    if (H <= 0 || W <= 0 || (H % vcfg.spatial_merge_size) != 0 || (W % vcfg.spatial_merge_size) != 0) {
        return Status::error(StatusCode::InvalidArg, "LFM3 vision grid H,W must be positive multiples of spatial_merge_size");
    }
    const int64_t N = static_cast<int64_t>(H) * static_cast<int64_t>(W);
    const int64_t C = vcfg.hidden_size;
    const int64_t HQ = vcfg.num_attention_heads;
    const int64_t HKV = vcfg.num_key_value_heads;
    const int64_t D = C / HQ;
    const int64_t patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    const int64_t ds = vcfg.downsample_factor;
    const int64_t ds2 = ds * ds;
    if ((N % ds2) != 0) {
        return Status::error(StatusCode::InvalidArg, "LFM3 vision token count must be divisible by downsample_factor^2");
    }
    const int64_t N_out = N / ds2;

    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;

    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(VisionInputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(name);
        if (!wt) return Status::error(StatusCode::NotFound, "missing LFM3 vision weight: " + name);
        return bind_in(name, wt->desc, wt->device_ptr, tid);
    };
    auto linear = [&](uint32_t x, const std::string& wn, uint32_t& out) -> Status {
        const WeightTensor* wt = weights.find(wn);
        if (!wt) return Status::error(StatusCode::NotFound, "missing LFM3 vision weight: " + wn);
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        std::vector<uint32_t> o;
        if (wt->desc.dtype == DType::INT8) {
            if (!vloom) return Status::error(StatusCode::VerifyFailed, "INT8 vision weight requires .vloom QMET: " + wn);
            const LoomQuantEntry* qe = vloom->find_quant_for_tensor(wn);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET for vision weight: " + wn);
            }
            uint32_t ws = 0;
            if (Status st = bind_w(qe->scale_tensor, ws); !st) return st;
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : int64_t{0});
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x, w, ws}, 1, qa, {}, o); !st) return st;
        } else {
            AttrMap la;
            la.set("trans_b", true);
            if (Status st = gb.add_node("core", "linear", {x, w}, 1, la, {}, o); !st) return st;
        }
        out = o[0];
        return Status::ok();
    };
    auto rmsnorm = [&](uint32_t x, const std::string& wn, uint32_t& out) -> Status {
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        AttrMap na;
        na.set("eps", vcfg.norm_eps);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "rmsnorm", {x, w}, 1, na, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto reshape = [&](uint32_t x, const std::vector<int64_t>& sh, uint32_t& out) -> Status {
        AttrMap a;
        a.set("shape", sh);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "reshape", {x}, 1, a, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto add = [&](uint32_t a, uint32_t b, uint32_t& out) -> Status {
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "add", {a, b}, 1, AttrMap{}, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto mul = [&](uint32_t a, uint32_t b, uint32_t& out) -> Status {
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "mul", {a, b}, 1, AttrMap{}, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };

    uint32_t pix_tid = 0, pos_tid = 0, cos_tid = 0, sin_tid = 0;
    if (Status st = bind_in("pixel_values", TensorDesc::make_dense(DType::BF16, {N, patch_dim}), d_pixels, pix_tid); !st) return st;
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {N}), d_pos_ids, pos_tid); !st) return st;
    if (Status st = bind_in("cos", TensorDesc::make_dense(DType::BF16, {N, D / 2}), d_cos, cos_tid); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(DType::BF16, {N, D / 2}), d_sin, sin_tid); !st) return st;

    uint32_t h = 0, h0 = 0;
    if (Status st = linear(pix_tid, "model.vision_tower.patchifier.weight", h0); !st) return st;
    if (Status st = rmsnorm(h0, "model.vision_tower.embedding_norm.weight", h); !st) return st;

    AttrMap rope_attrs;
    rope_attrs.set("head_dim", D);
    rope_attrs.set("interleaved", false);

    for (int64_t l = 0; l < vcfg.num_hidden_layers; ++l) {
        const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        uint32_t op_norm = 0, op_out = 0;
        if (Status st = rmsnorm(h, p + "operator_norm.weight", op_norm); !st) return st;

        if (vcfg.layer_is_attn[static_cast<size_t>(l)] != 0u) {
            uint32_t ql = 0, kl = 0, vl = 0;
            if (Status st = linear(op_norm, p + "self_attn.q_proj.weight", ql); !st) return st;
            if (Status st = linear(op_norm, p + "self_attn.k_proj.weight", kl); !st) return st;
            if (Status st = linear(op_norm, p + "self_attn.v_proj.weight", vl); !st) return st;
            uint32_t q3 = 0, k3 = 0, v3 = 0;
            if (Status st = reshape(ql, {N, HQ, D}, q3); !st) return st;
            if (Status st = reshape(kl, {N, HKV, D}, k3); !st) return st;
            if (Status st = reshape(vl, {N, HKV, D}, v3); !st) return st;
            uint32_t qn = 0, kn = 0;
            if (Status st = rmsnorm(q3, p + "self_attn.q_layernorm.weight", qn); !st) return st;
            if (Status st = rmsnorm(k3, p + "self_attn.k_layernorm.weight", kn); !st) return st;
            std::vector<uint32_t> ro;
            if (Status st = gb.add_node("core", "rope", {qn, kn, cos_tid, sin_tid, pos_tid}, 2, rope_attrs, {}, ro); !st) return st;
            AttrMap sa;
            sa.set("causal", false);
            sa.set("scale", 0.0);
            std::vector<uint32_t> so;
            if (Status st = gb.add_node("core", "sdpa", {ro[0], ro[1], v3}, 1, sa, {}, so); !st) return st;
            uint32_t flat = 0;
            if (Status st = reshape(so[0], {N, C}, flat); !st) return st;
            if (Status st = linear(flat, p + "self_attn.out_proj.weight", op_out); !st) return st;
        } else {
            uint32_t in_p = 0;
            if (Status st = linear(op_norm, p + "conv.in_proj.weight", in_p); !st) return st;
            AttrMap spa;
            spa.set("axis", int64_t{1});
            spa.set("sizes", std::vector<int64_t>{C, C, C});
            std::vector<uint32_t> sp;
            if (Status st = gb.add_node("core", "split_axis", {in_p}, 3, spa, {}, sp); !st) return st;
            uint32_t bg = 0;
            if (Status st = mul(sp[0], sp[2], bg); !st) return st;
            uint32_t w_conv = 0;
            if (Status st = bind_w(p + "conv.spatial_conv.weight", w_conv); !st) return st;
            AttrMap ca;
            ca.set("height", static_cast<int64_t>(H));
            ca.set("width", static_cast<int64_t>(W));
            ca.set("merge_size", vcfg.spatial_merge_size);
            std::vector<uint32_t> co;
            if (Status st = gb.add_node("core", "lfm3_vision_conv2d", {bg, sp[1], w_conv}, 1, ca, {}, co); !st) return st;
            if (Status st = linear(co[0], p + "conv.out_proj.weight", op_out); !st) return st;
        }

        uint32_t h1 = 0, fn = 0, g = 0, u = 0, act = 0, d = 0, h2 = 0;
        if (Status st = add(h, op_out, h1); !st) return st;
        if (Status st = rmsnorm(h1, p + "ffn_norm.weight", fn); !st) return st;
        if (Status st = linear(fn, p + "feed_forward.w1.weight", g); !st) return st;
        if (Status st = linear(fn, p + "feed_forward.w3.weight", u); !st) return st;
        std::vector<uint32_t> sm;
        if (Status st = gb.add_node("core", "silu_mul", {g, u}, 1, AttrMap{}, {}, sm); !st) return st;
        act = sm[0];
        if (Status st = linear(act, p + "feed_forward.w2.weight", d); !st) return st;
        if (Status st = add(h1, d, h2); !st) return st;
        h = h2;
    }

    // Multimodal projector: LayerNorm -> merge 2x2 -> Linear1 + bias + GELU -> Linear2 + bias.
    uint32_t ln_w = 0, ln_b = 0;
    if (Status st = bind_w("model.multi_modal_projector.layer_norm.weight", ln_w); !st) return st;
    if (Status st = bind_w("model.multi_modal_projector.layer_norm.bias", ln_b); !st) return st;
    AttrMap lna;
    lna.set("eps", vcfg.projector_layer_norm_eps);
    std::vector<uint32_t> lno;
    if (Status st = gb.add_node("core", "layernorm", {h, ln_w, ln_b}, 1, lna, {}, lno); !st) return st;

    uint32_t merged = 0, p1 = 0, p1_b = 0, p2 = 0, p2_b = 0;
    if (Status st = reshape(lno[0], {N_out, C * ds2}, merged); !st) return st;
    if (Status st = linear(merged, "model.multi_modal_projector.linear_1.weight", p1); !st) return st;
    if (Status st = bind_w("model.multi_modal_projector.linear_1.bias", p1_b); !st) return st;
    std::vector<uint32_t> geluo;
    if (Status st = gb.add_node("core", "bias_gelu", {p1, p1_b}, 1, AttrMap{}, {}, geluo); !st) return st;

    if (Status st = linear(geluo[0], "model.multi_modal_projector.linear_2.weight", p2); !st) return st;
    if (Status st = bind_w("model.multi_modal_projector.linear_2.bias", p2_b); !st) return st;
    std::vector<uint32_t> out_o;
    if (Status st = gb.add_node("core", "bias_add", {p2, p2_b}, 1, AttrMap{}, {}, out_o); !st) return st;

    if (Status st = gb.mark_output(out_o[0], "vis_embeds"); !st) return st;
    return gb.finalize(out_graph);
}

} // namespace loom
