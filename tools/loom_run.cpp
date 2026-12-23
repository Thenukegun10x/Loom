#include "loom/graph.hpp"
#include "loom/kv_cache.hpp"
#include "loom/loom_container.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/sampler.hpp"
#include "loom/tokenizer.hpp"
#include "loom/weight_store.hpp"
#include "register_kernels_gfx1201.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace loom;

namespace {

int select_gfx1201_device() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
            std::string arch(prop.gcnArchName);
            if (arch.rfind("gfx1201", 0) == 0) {
                std::fprintf(stderr, "[loom_run] device %d: %s (%s)\n", i, prop.name, prop.gcnArchName);
                return i;
            }
        }
    }
    return 0;
}

bool hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "[loom_run] HIP error in %s: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::strtol(tok.c_str(), nullptr, 10)));
    }
    return out;
}

bool is_eos(int32_t id, const std::vector<int32_t>& eos_ids) {
    return std::find(eos_ids.begin(), eos_ids.end(), id) != eos_ids.end();
}

void build_rope_tables_bf16(uint32_t max_seq, uint32_t head_dim, double theta,
                            std::vector<uint16_t>& cos_out, std::vector<uint16_t>& sin_out) {
    const uint32_t half_d = head_dim / 2u;
    cos_out.resize(static_cast<size_t>(max_seq) * half_d);
    sin_out.resize(static_cast<size_t>(max_seq) * half_d);
    std::vector<double> inv_freq(half_d);
    for (uint32_t i = 0; i < half_d; ++i) {
        const double exp_v = static_cast<double>(2u * i) / static_cast<double>(head_dim);
        inv_freq[i] = 1.0 / std::pow(theta, exp_v);
    }
    for (uint32_t p = 0; p < max_seq; ++p) {
        const size_t base = static_cast<size_t>(p) * half_d;
        for (uint32_t i = 0; i < half_d; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[i];
            cos_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::cos(ang)));
            sin_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::sin(ang)));
        }
    }
}

struct InputBind {
    uint32_t idx = 0;
    void* ptr = nullptr;
};

Status build_decoder_graph(const OpsetRegistry& opset,
                            const ModelConfig& cfg,
                            const WeightStore& weights,
                            const LoomContainer* loom_c,
                            int32_t act_group_override,
                            KvCache& kv,
                            uint32_t max_seq,
                            uint32_t M,
                            bool emit_lm_head,
                            void* d_tok_ids,
                            void* d_cos,
                            void* d_sin,
                            Graph& out_graph,
                            std::vector<InputBind>& out_binds,
                            const std::vector<int32_t>* tap_layers = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    std::vector<int32_t> tap_list;
    std::vector<uint32_t> tap_tids;
    std::vector<int32_t> tap_slot_by_layer;
    if (tap_layers && !tap_layers->empty()) {
        tap_list = *tap_layers;
        tap_tids.assign(tap_list.size(), kInvalidId);
        tap_slot_by_layer.assign(cfg.num_hidden_layers, -1);
        for (size_t i = 0; i < tap_list.size(); ++i) {
            const int32_t l = tap_list[i];
            if (l < 0 || static_cast<uint32_t>(l) >= cfg.num_hidden_layers) {
                return Status::error(StatusCode::InvalidArg, "target tap layer id out of range");
            }
            tap_slot_by_layer[static_cast<size_t>(l)] = static_cast<int32_t>(i);
        }
    }
    auto bind_w = [&](const std::string& wname, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        return bind_in(wname, wt->desc, wt->device_ptr, tid);
    };
    AttrMap lin_attrs;
    lin_attrs.set("trans_b", true);
    auto emit_linear = [&](uint32_t x_tid, const std::string& wname, uint32_t w_tid, uint32_t& out_tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        std::vector<uint32_t> o;
        if (wt->desc.dtype == DType::INT4_SYM_G) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "INT4 weight requires .loom QMET metadata: " + wname);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT4 weight: " + wname);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            const int64_t wg = static_cast<int64_t>(qe->group_size);
            const int64_t k_dim = wt->desc.dims[wt->desc.rank - 1];
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            int64_t ag = act_group_override;
            if (ag < 0) {
                if (rb == 128 && wg == k_dim) ag = 0;
                else if (rb == 128) ag = 128;
                else ag = 32;
            }
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("group_size", wg);
            qa.set("act_group_size", ag);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i4_w4a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, o); !st) return st;
            out_tid = o[0];
            return Status::ok();
        }
        if (Status st = gb.add_node("core", "linear", {x_tid, w_tid}, 1, lin_attrs, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };

    const DType dt = cfg.dtype;
    const int64_t Mi = static_cast<int64_t>(M);
    const int64_t HQ = static_cast<int64_t>(cfg.num_attention_heads);
    const int64_t HKV = static_cast<int64_t>(cfg.num_key_value_heads);
    const int64_t D = static_cast<int64_t>(cfg.head_dim);
    const int64_t Q_DIM = HQ * D;
    const int64_t half_d = D / 2;

    uint32_t tok_id = 0, pos_ids = 0, seq_len = 0, cos_t = 0, sin_t = 0;
    if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok_ids, tok_id); !st) return st;
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), kv.pos_ids_ptr(), pos_ids); !st) return st;
    if (Status st = bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), kv.seq_len_ptr(), seq_len); !st) return st;
    if (Status st = bind_in("cos", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), half_d}), d_cos, cos_t); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), half_d}), d_sin, sin_t); !st) return st;

    uint32_t w_emb = 0;
    if (Status st = bind_w("model.embed_tokens.weight", w_emb); !st) return st;

    std::vector<uint32_t> tmp;
    if (Status st = gb.add_node("core", "embedding", {w_emb, tok_id}, 1, AttrMap{}, {}, tmp); !st) return st;
    uint32_t h = tmp[0];

    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", static_cast<int64_t>(D));
    rope_attrs.set("interleaved", false);
    AttrMap sdpa_attrs;
    sdpa_attrs.set("causal", true);
    sdpa_attrs.set("scale", 0.0);
    AttrMap r_q_attrs;
    r_q_attrs.set("shape", std::vector<int64_t>{Mi, HQ, D});
    AttrMap r_qg_attrs;
    r_qg_attrs.set("shape", std::vector<int64_t>{Mi, HQ, D * 2});
    AttrMap split_qg_attrs;
    split_qg_attrs.set("axis", static_cast<int64_t>(2));
    split_qg_attrs.set("sizes", std::vector<int64_t>{D, D});
    AttrMap r_kv_attrs;
    r_kv_attrs.set("shape", std::vector<int64_t>{Mi, HKV, D});
    AttrMap r_flat_attrs;
    r_flat_attrs.set("shape", std::vector<int64_t>{Mi, Q_DIM});

    const TensorDesc kv_desc = kv.kv_desc();

    struct I4Meta {
        const WeightTensor* wt = nullptr;
        const LoomQuantEntry* qe = nullptr;
        int64_t wg = 0;
        int64_t ag = 0;
        int64_t rb = 0;
        int64_t seed = 1337;
    };
    auto get_i4_meta = [&](const std::string& wname, I4Meta& m, bool force_grouped_act = false) -> bool {
        m.wt = weights.find(wname);
        if (!m.wt || m.wt->desc.dtype != DType::INT4_SYM_G || !loom_c) return false;
        m.qe = loom_c->find_quant_for_tensor(wname);
        if (!m.qe || m.qe->scale_tensor.empty()) return false;
        m.wg = static_cast<int64_t>(m.qe->group_size);
        const int64_t k_dim = m.wt->desc.dims[m.wt->desc.rank - 1];
        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
        m.ag = act_group_override;
        if (m.ag < 0) {
            if (m.rb == 128 && m.wg == k_dim) m.ag = force_grouped_act ? 128 : 0;
            else if (m.rb == 128) m.ag = 128;
            else m.ag = 32;
        } else if (force_grouped_act && m.ag == 0) {
            m.ag = 128;
        }
        m.seed = static_cast<int64_t>(m.qe->rot_seed);
        return true;
    };
    auto same_i4_cfg = [](const I4Meta& a, const I4Meta& b) -> bool {
        return a.wg == b.wg && a.ag == b.ag && a.rb == b.rb && a.seed == b.seed &&
               a.wt->desc.dims[a.wt->desc.rank - 1] == b.wt->desc.dims[b.wt->desc.rank - 1];
    };

    auto emit_dense_mlp = [&](const std::string& gn, const std::string& un, const std::string& dn,
                              bool use_preq_x, uint32_t xq_in, uint32_t xs_in, uint32_t xsum_in,
                              const I4Meta& mx, uint32_t x_bf16, uint32_t& out_tid) -> Status {
        uint32_t w_g = 0, w_u = 0, w_d = 0;
        if (Status st = bind_w(gn, w_g); !st) return st;
        if (Status st = bind_w(un, w_u); !st) return st;
        if (Status st = bind_w(dn, w_d); !st) return st;
        I4Meta mg, mu, md;
        const bool want_grp_act = use_preq_x && (mx.ag == 128);
        const bool has_gu = get_i4_meta(gn, mg, want_grp_act) && get_i4_meta(un, mu, want_grp_act) && same_i4_cfg(mg, mu) &&
                            (mg.wt->desc.dims[1] % 128) == 0;
        if (use_preq_x && has_gu && same_i4_cfg(mx, mg)) {
            uint32_t wsg = 0, wsu = 0;
            if (Status st = bind_w(mg.qe->scale_tensor, wsg); !st) return st;
            if (Status st = bind_w(mu.qe->scale_tensor, wsu); !st) return st;
            const bool has_d = get_i4_meta(dn, md, want_grp_act);
            const int64_t gn_dim = mg.wt->desc.dims[0];
            const int64_t gk_dim = mg.wt->desc.dims[1];
            const bool can_gu_q8 =
                (M == 1u) && has_d &&
                ((mg.wg == 32 && mg.ag == 128 && md.wg == 32 && md.ag == 128 && md.rb == 128 && (gn_dim % 128) == 0) ||
                 (mg.wg == 32 && mg.ag == 32 && md.wg == 32 && md.ag == 32 && md.rb == 0 && (gn_dim % 32) == 0) ||
                 (mg.wg == gk_dim && mg.ag == 128 && md.wg == gn_dim && md.ag == 128 && md.rb == 128 && (gn_dim % 128) == 0));
            if (can_gu_q8) {
                uint32_t wsd = 0;
                if (Status st = bind_w(md.qe->scale_tensor, wsd); !st) return st;
                AttrMap guqa;
                guqa.set("group_size", mg.wg);
                guqa.set("act_group_size", mg.ag);
                guqa.set("out_group_size", md.wg);
                guqa.set("out_act_group_size", md.ag);
                guqa.set("out_rot_block", md.rb);
                guqa.set("out_rot_seed", md.seed);
                std::vector<uint32_t> ox3;
                if (Status st = gb.add_node("core", "linear_i4_w4a8_gu_silu_q8", {xq_in, xs_in, xsum_in, w_g, wsg, w_u, wsu}, 3, guqa, {}, ox3); !st) return st;
                AttrMap da;
                da.set("group_size", md.wg);
                da.set("act_group_size", md.ag);
                da.set("trans_b", true);
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {ox3[0], ox3[1], ox3[2], w_d, wsd}, 1, da, {}, tmp); !st) return st;
                out_tid = tmp[0];
                return Status::ok();
            }
            AttrMap pa;
            pa.set("group_size", mg.wg);
            pa.set("act_group_size", mg.ag);
            uint32_t mlp_mid = 0;
            if (M == 1u) {
                if (Status st = gb.add_node("core", "linear_i4_w4a8_gu_silu", {xq_in, xs_in, xsum_in, w_g, wsg, w_u, wsu}, 1, pa, {}, tmp); !st) return st;
                mlp_mid = tmp[0];
            } else {
                pa.set("trans_b", true);
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq_in, xs_in, xsum_in, w_g, wsg}, 1, pa, {}, tmp); !st) return st;
                const uint32_t gate = tmp[0];
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq_in, xs_in, xsum_in, w_u, wsu}, 1, pa, {}, tmp); !st) return st;
                const uint32_t up = tmp[0];
                if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, tmp); !st) return st;
                mlp_mid = tmp[0];
            }
            return emit_linear(mlp_mid, dn, w_d, out_tid);
        }
        uint32_t gate = 0, up = 0;
        if (Status st = emit_linear(x_bf16, gn, w_g, gate); !st) return st;
        if (Status st = emit_linear(x_bf16, un, w_u, up); !st) return st;
        if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, tmp); !st) return st;
        return emit_linear(tmp[0], dn, w_d, out_tid);
    };

    bool has_pending_res = false;
    uint32_t pending_res = 0;

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t w_n1 = 0, w_q = 0, w_k = 0, w_v = 0, w_o = 0, w_n2 = 0;
        uint32_t kc = 0, vc = 0;
        const std::string qn = p + "self_attn.q_proj.weight";
        const std::string kn = p + "self_attn.k_proj.weight";
        const std::string vn = p + "self_attn.v_proj.weight";
        const std::string on = p + "self_attn.o_proj.weight";
        if (Status st = bind_w(p + "input_layernorm.weight", w_n1); !st) return st;
        if (Status st = bind_w(qn, w_q); !st) return st;
        if (Status st = bind_w(kn, w_k); !st) return st;
        if (Status st = bind_w(vn, w_v); !st) return st;
        if (Status st = bind_w(on, w_o); !st) return st;
        if (Status st = bind_w(p + "post_attention_layernorm.weight", w_n2); !st) return st;
        if (Status st = bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, kv.layer_k(l), kc); !st) return st;
        if (Status st = bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, kv.layer_v(l), vc); !st) return st;
        uint32_t ks = 0, vs = 0;
        if (kv.is_int8()) {
            const TensorDesc kvs_desc = kv.kv_scale_desc();
            if (Status st = bind_in("l" + std::to_string(l) + ".k_scale", kvs_desc, kv.layer_k_scale(l), ks); !st) return st;
            if (Status st = bind_in("l" + std::to_string(l) + ".v_scale", kvs_desc, kv.layer_v_scale(l), vs); !st) return st;
        }

        const WeightTensor* wt_q = weights.find(qn);
        const bool is_gated_attn = wt_q && (wt_q->desc.dims[0] == Q_DIM * 2);

        uint32_t q_lin = 0, k_lin = 0, v_lin = 0;
        I4Meta mq, mk, mv;
        if (get_i4_meta(qn, mq) && get_i4_meta(kn, mk) && get_i4_meta(vn, mv) &&
            same_i4_cfg(mq, mk) && same_i4_cfg(mq, mv) && (mq.wt->desc.dims[1] % 128) == 0) {
            uint32_t wsq = 0, wsk = 0, wsv = 0;
            if (Status st = bind_w(mq.qe->scale_tensor, wsq); !st) return st;
            if (Status st = bind_w(mk.qe->scale_tensor, wsk); !st) return st;
            if (Status st = bind_w(mv.qe->scale_tensor, wsv); !st) return st;
            AttrMap rq_attrs;
            rq_attrs.set("eps", cfg.rms_norm_eps);
            rq_attrs.set("group_size", mq.wg);
            rq_attrs.set("act_group_size", mq.ag);
            rq_attrs.set("rot_block", mq.rb);
            rq_attrs.set("rot_seed", mq.seed);
            uint32_t xq = 0, xs = 0, xsum = 0;
            if (has_pending_res) {
                std::vector<uint32_t> q4o;
                if (Status st = gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {h, pending_res, w_n1}, 4, rq_attrs, {}, q4o); !st) return st;
                h = q4o[0]; xq = q4o[1]; xs = q4o[2]; xsum = q4o[3];
                has_pending_res = false;
            } else {
                std::vector<uint32_t> q3o;
                if (Status st = gb.add_node("core", "rmsnorm_rwht_quant_a8", {h, w_n1}, 3, rq_attrs, {}, q3o); !st) return st;
                xq = q3o[0]; xs = q3o[1]; xsum = q3o[2];
            }
            AttrMap pa;
            pa.set("group_size", mq.wg);
            pa.set("act_group_size", mq.ag);
            if (M == 1u) {
                std::vector<uint32_t> qkvo;
                if (Status st = gb.add_node("core", "linear_i4_w4a8_qkv", {xq, xs, xsum, w_q, wsq, w_k, wsk, w_v, wsv}, 3, pa, {}, qkvo); !st) return st;
                q_lin = qkvo[0];
                k_lin = qkvo[1];
                v_lin = qkvo[2];
            } else {
                pa.set("trans_b", true);
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_q, wsq}, 1, pa, {}, tmp); !st) return st;
                q_lin = tmp[0];
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_k, wsk}, 1, pa, {}, tmp); !st) return st;
                k_lin = tmp[0];
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_v, wsv}, 1, pa, {}, tmp); !st) return st;
                v_lin = tmp[0];
            }
        } else {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            if (Status st = gb.add_node("core", "rmsnorm", {h, w_n1}, 1, norm_attrs, {}, tmp); !st) return st;
            const uint32_t n1 = tmp[0];
            if (Status st = emit_linear(n1, qn, w_q, q_lin); !st) return st;
            if (Status st = emit_linear(n1, kn, w_k, k_lin); !st) return st;
            if (Status st = emit_linear(n1, vn, w_v, v_lin); !st) return st;
        }

        uint32_t q3 = 0, attn_gate = 0;
        if (is_gated_attn) {
            if (Status st = gb.add_node("core", "reshape", {q_lin}, 1, r_qg_attrs, {}, tmp); !st) return st;
            std::vector<uint32_t> qg_out;
            if (Status st = gb.add_node("core", "split_axis", {tmp[0]}, 2, split_qg_attrs, {}, qg_out); !st) return st;
            q3 = qg_out[0];
            attn_gate = qg_out[1];
        } else {
            if (Status st = gb.add_node("core", "reshape", {q_lin}, 1, r_q_attrs, {}, tmp); !st) return st;
            q3 = tmp[0];
        }
        if (Status st = gb.add_node("core", "reshape", {k_lin}, 1, r_kv_attrs, {}, tmp); !st) return st;
        const uint32_t k3 = tmp[0];
        if (Status st = gb.add_node("core", "reshape", {v_lin}, 1, r_kv_attrs, {}, tmp); !st) return st;
        const uint32_t v3 = tmp[0];

        std::vector<uint32_t> q_rot;
        if (kv.is_int8()) {
            if (Status st = gb.add_node("core", "rope_kv_append_i8", {q3, k3, v3, cos_t, sin_t, pos_ids, kc, vc, ks, vs}, 1, rope_attrs, {}, q_rot); !st) return st;
            if (Status st = gb.add_node("core", "sdpa_kv_i8", {q_rot[0], kc, vc, ks, vs, seq_len}, 1, sdpa_attrs, {}, tmp); !st) return st;
        } else {
            if (Status st = gb.add_node("core", "rope_kv_append", {q3, k3, v3, cos_t, sin_t, pos_ids, kc, vc}, 1, rope_attrs, {}, q_rot); !st) return st;
            if (Status st = gb.add_node("core", "sdpa", {q_rot[0], kc, vc, seq_len}, 1, sdpa_attrs, {}, tmp); !st) return st;
        }
        uint32_t attn_out = tmp[0];
        if (is_gated_attn) {
            if (Status st = gb.add_node("core", "sigmoid_mul", {attn_out, attn_gate}, 1, AttrMap{}, {}, tmp); !st) return st;
            attn_out = tmp[0];
        }
        if (Status st = gb.add_node("core", "reshape", {attn_out}, 1, r_flat_attrs, {}, tmp); !st) return st;
        uint32_t o_lin = 0;
        if (Status st = emit_linear(tmp[0], on, w_o, o_lin); !st) return st;
        pending_res = o_lin;
        has_pending_res = true;

        // Dynamic FFN selection: MoE if `mlp.gate.weight` exists, else dense SwiGLU.
        const std::string router_n = p + "mlp.gate.weight";
        const std::string rbias_n = p + "mlp.gate.e_score_correction_bias";
        const std::string eg_n = p + "mlp.experts.gate_proj.weight";
        const std::string eu_n = p + "mlp.experts.up_proj.weight";
        const std::string ed_n = p + "mlp.experts.down_proj.weight";
        const std::string sg_n = p + "mlp.shared_experts.gate_proj.weight";
        const std::string su_n = p + "mlp.shared_experts.up_proj.weight";
        const std::string sd_n = p + "mlp.shared_experts.down_proj.weight";

        uint32_t mlp_out = 0;
        if (weights.find(router_n) != nullptr) {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            if (Status st = gb.add_node("core", "rmsnorm", {h, w_n2}, 1, norm_attrs, {}, tmp); !st) return st;
            const uint32_t n2 = tmp[0];

            uint32_t w_r = 0;
            if (Status st = bind_w(router_n, w_r); !st) return st;
            uint32_t r_logits = 0;
            if (Status st = emit_linear(n2, router_n, w_r, r_logits); !st) return st;

            const bool has_rbias = (weights.find(rbias_n) != nullptr);
            std::vector<uint32_t> route_ins = {r_logits};
            if (has_rbias) {
                uint32_t w_rb = 0;
                if (Status st = bind_w(rbias_n, w_rb); !st) return st;
                route_ins.push_back(w_rb);
            }
            const WeightTensor* wt_eg = weights.find(eg_n);
            if (!wt_eg || wt_eg->desc.rank != 3) {
                return Status::error(StatusCode::NotFound, "MoE layer requires stacked 3D expert tensor: " + eg_n);
            }
            const int64_t num_e = wt_eg->desc.dims[0];
            const int64_t top_k = cfg.num_experts_per_tok > 0 ? static_cast<int64_t>(cfg.num_experts_per_tok) : 1;
            const std::string score_fn = cfg.router_score_fn.empty() ? (has_rbias ? "sigmoid" : "softmax") : cfg.router_score_fn;
            AttrMap ra;
            ra.set("top_k", top_k);
            ra.set("score_fn", score_fn);
            ra.set("norm_topk_prob", cfg.norm_topk_prob);
            ra.set("route_scale", cfg.routed_scaling_factor);
            std::vector<uint32_t> route_out;
            if (Status st = gb.add_node("core", "moe_topk_route", route_ins, 2, ra, {}, route_out); !st) return st;
            const uint32_t topk_ids = route_out[0];
            const uint32_t topk_w = route_out[1];

            I4Meta meg, meu, med;
            if (!get_i4_meta(eg_n, meg, true) || !get_i4_meta(eu_n, meu, true) || !get_i4_meta(ed_n, med, true) ||
                !same_i4_cfg(meg, meu)) {
                return Status::error(StatusCode::Unsupported, "MoE layer requires matching INT4 stacked experts: " + p);
            }
            uint32_t w_eg = 0, w_eu = 0, w_ed = 0, ws_eg = 0, ws_eu = 0, ws_ed = 0;
            if (Status st = bind_w(eg_n, w_eg); !st) return st;
            if (Status st = bind_w(eu_n, w_eu); !st) return st;
            if (Status st = bind_w(ed_n, w_ed); !st) return st;
            if (Status st = bind_w(meg.qe->scale_tensor, ws_eg); !st) return st;
            if (Status st = bind_w(meu.qe->scale_tensor, ws_eu); !st) return st;
            if (Status st = bind_w(med.qe->scale_tensor, ws_ed); !st) return st;

            AttrMap aq_attrs;
            aq_attrs.set("group_size", meg.wg);
            aq_attrs.set("act_group_size", meg.ag);
            aq_attrs.set("rot_block", meg.rb);
            aq_attrs.set("rot_seed", meg.seed);
            std::vector<uint32_t> xq3;
            if (Status st = gb.add_node("core", "act_rwht_quant_a8", {n2}, 3, aq_attrs, {}, xq3); !st) return st;

            std::vector<uint32_t> gu_ins = {xq3[0], xq3[1], xq3[2], topk_ids, w_eg, ws_eg, w_eu, ws_eu};
            std::vector<uint32_t> eo_pair;
            if (M > 1u) {
                AttrMap aa;
                aa.set("num_experts", num_e);
                if (Status st = gb.add_node("core", "moe_align_sort", {topk_ids}, 2, aa, {}, eo_pair); !st) return st;
                gu_ins.push_back(eo_pair[0]);
                gu_ins.push_back(eo_pair[1]);
            }
            AttrMap guqa;
            guqa.set("group_size", meg.wg);
            guqa.set("act_group_size", meg.ag);
            guqa.set("out_group_size", med.wg);
            guqa.set("out_act_group_size", med.ag);
            guqa.set("out_rot_block", med.rb);
            guqa.set("out_rot_seed", med.seed);
            std::vector<uint32_t> ox3;
            if (Status st = gb.add_node("core", "moe_i4_w4a8_gu_silu_q8", gu_ins, 3, guqa, {}, ox3); !st) return st;

            std::vector<uint32_t> dn_ins = {ox3[0], ox3[1], ox3[2], topk_ids, w_ed, ws_ed};
            if (M > 1u) {
                dn_ins.push_back(eo_pair[0]);
                dn_ins.push_back(eo_pair[1]);
            }
            AttrMap dna;
            dna.set("group_size", med.wg);
            dna.set("act_group_size", med.ag);
            dna.set("trans_b", true);
            if (Status st = gb.add_node("core", "moe_i4_w4a8_down", dn_ins, 1, dna, {}, tmp); !st) return st;
            if (Status st = gb.add_node("core", "moe_weighted_reduce", {tmp[0], topk_w}, 1, AttrMap{}, {}, tmp); !st) return st;
            mlp_out = tmp[0];

            if (weights.find(sg_n) != nullptr) {
                uint32_t shared_out = 0;
                if (Status st = emit_dense_mlp(sg_n, su_n, sd_n, true, xq3[0], xq3[1], xq3[2], meg, n2, shared_out); !st) return st;
                if (Status st = gb.add_node("core", "add", {mlp_out, shared_out}, 1, AttrMap{}, {}, tmp); !st) return st;
                mlp_out = tmp[0];
            }
        } else {
            const std::string gn = p + "mlp.gate_proj.weight";
            const std::string un = p + "mlp.up_proj.weight";
            const std::string dn = p + "mlp.down_proj.weight";
            I4Meta mg, mu;
            const bool can_gu = get_i4_meta(gn, mg) && get_i4_meta(un, mu) && same_i4_cfg(mg, mu) &&
                                (mg.wt->desc.dims[1] % 128) == 0;
            if (can_gu) {
                AttrMap rq_attrs;
                rq_attrs.set("eps", cfg.rms_norm_eps);
                rq_attrs.set("group_size", mg.wg);
                rq_attrs.set("act_group_size", mg.ag);
                rq_attrs.set("rot_block", mg.rb);
                rq_attrs.set("rot_seed", mg.seed);
                std::vector<uint32_t> q4o;
                if (Status st = gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {h, pending_res, w_n2}, 4, rq_attrs, {}, q4o); !st) return st;
                h = q4o[0];
                has_pending_res = false;
                if (Status st = emit_dense_mlp(gn, un, dn, true, q4o[1], q4o[2], q4o[3], mg, h, mlp_out); !st) return st;
            } else {
                if (has_pending_res) {
                    if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                    h = tmp[0];
                    has_pending_res = false;
                }
                if (Status st = gb.add_node("core", "rmsnorm", {h, w_n2}, 1, norm_attrs, {}, tmp); !st) return st;
                if (Status st = emit_dense_mlp(gn, un, dn, false, 0, 0, 0, I4Meta{}, tmp[0], mlp_out); !st) return st;
            }
        }
        pending_res = mlp_out;
        has_pending_res = true;
        if (!tap_list.empty() && tap_slot_by_layer[l] >= 0) {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            tap_tids[static_cast<size_t>(tap_slot_by_layer[l])] = h;
        }
    }

    if (has_pending_res) {
        if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
        h = tmp[0];
    }

    auto mark_taps = [&]() -> Status {
        for (size_t i = 0; i < tap_list.size(); ++i) {
            if (tap_tids[i] == kInvalidId) {
                return Status::error(StatusCode::Internal, "target tap layer was not captured");
            }
            if (Status st = gb.mark_output(tap_tids[i], "tap_l" + std::to_string(tap_list[i])); !st) return st;
        }
        return Status::ok();
    };

    if (!emit_lm_head) {
        if (Status st = gb.mark_output(h, "hidden"); !st) return st;
        if (Status st = mark_taps(); !st) return st;
        return gb.finalize(out_graph);
    }

    const std::string lm_name = cfg.tie_word_embeddings ? "model.embed_tokens.weight" : "lm_head.weight";
    uint32_t w_fn = 0, w_lm = 0;
    if (Status st = bind_w("model.norm.weight", w_fn); !st) return st;
    if (cfg.tie_word_embeddings) {
        w_lm = w_emb;
    } else {
        if (Status st = bind_w(lm_name, w_lm); !st) return st;
    }

    if (Status st = gb.add_node("core", "rmsnorm", {h, w_fn}, 1, norm_attrs, {}, tmp); !st) return st;
    uint32_t logits_tid = 0;
    if (Status st = emit_linear(tmp[0], lm_name, w_lm, logits_tid); !st) return st;
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    if (Status st = mark_taps(); !st) return st;
    return gb.finalize(out_graph);
}

Status build_lm_head_graph(const OpsetRegistry& opset,
                           const ModelConfig& cfg,
                           const WeightStore& weights,
                           const LoomContainer* loom_c,
                           int32_t act_group_override,
                           void* d_h_last,
                           Graph& out_graph,
                           std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    const std::string lm_name = cfg.tie_word_embeddings ? "model.embed_tokens.weight" : "lm_head.weight";
    const WeightTensor* w_fn = weights.find("model.norm.weight");
    const WeightTensor* w_lm = weights.find(lm_name);
    if (!w_fn || !w_lm) return Status::error(StatusCode::NotFound, "missing norm/lm_head weight");
    uint32_t h = 0, n = 0, lm = 0;
    if (Status st = bind_in("h_last", TensorDesc::make_dense(cfg.dtype, {1, static_cast<int64_t>(cfg.hidden_size)}), d_h_last, h); !st) return st;
    if (Status st = bind_in("model.norm.weight", w_fn->desc, w_fn->device_ptr, n); !st) return st;
    if (Status st = bind_in("lm_head.weight", w_lm->desc, w_lm->device_ptr, lm); !st) return st;
    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    std::vector<uint32_t> tmp;
    if (Status st = gb.add_node("core", "rmsnorm", {h, n}, 1, norm_attrs, {}, tmp); !st) return st;
    uint32_t logits_tid = 0;
    if (w_lm->desc.dtype == DType::INT4_SYM_G && loom_c) {
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(lm_name);
        if (!qe) return Status::error(StatusCode::VerifyFailed, "missing QMET for lm_head");
        const WeightTensor* ws = weights.find(qe->scale_tensor);
        if (!ws) return Status::error(StatusCode::NotFound, "missing lm_head scale tensor");
        uint32_t ws_tid = 0;
        if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
        const int64_t wg = static_cast<int64_t>(qe->group_size);
        const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        int64_t ag = act_group_override;
        if (ag < 0) ag = (rb == 128 && wg == w_lm->desc.dims[1]) ? 0 : (rb == 128 ? 128 : 32);
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("group_size", wg);
        qa.set("act_group_size", ag);
        qa.set("rot_block", rb);
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i4_w4a8", {tmp[0], lm, ws_tid}, 1, qa, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    } else {
        AttrMap lin_attrs;
        lin_attrs.set("trans_b", true);
        if (Status st = gb.add_node("core", "linear", {tmp[0], lm}, 1, lin_attrs, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    }
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    return gb.finalize(out_graph);
}

struct DSparkConfig {
    std::string arch;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t num_layers = 0;
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t vocab_size = 0;
    int64_t draft_vocab_size = 0;
    int64_t block_size = 0;
    int64_t mask_token_id = 0;
    int64_t markov_rank = 0;
    int64_t context_window = 0; // 0 = unlimited (runtime auto/default applies separately)
    int64_t lm_head_pad_m = 16;
    double rms_norm_eps = 1e-6;
    double rope_theta = 10000.0;
    std::string markov_head_type = "vanilla";
    bool enable_confidence_head = false;
    bool confidence_head_with_markov = true;
    bool sample_from_anchor = true;
    std::vector<int32_t> target_layer_ids;
    std::string fc_tensor;
    int64_t fc_split = 0;
};

Status load_dspark_config(const LoomContainer& c, DSparkConfig& d) {
    d.arch = c.meta_string("draft.arch", "");
    d.hidden_size = static_cast<int64_t>(c.meta_u64("draft.hidden_size", 0));
    d.intermediate_size = static_cast<int64_t>(c.meta_u64("draft.intermediate_size", 0));
    d.num_layers = static_cast<int64_t>(c.meta_u64("draft.num_layers", 0));
    d.num_heads = static_cast<int64_t>(c.meta_u64("draft.num_attention_heads", 0));
    d.num_kv_heads = static_cast<int64_t>(c.meta_u64("draft.num_kv_heads", 0));
    d.head_dim = static_cast<int64_t>(c.meta_u64("draft.head_dim", 0));
    d.vocab_size = static_cast<int64_t>(c.meta_u64("draft.vocab_size", 0));
    d.draft_vocab_size = static_cast<int64_t>(c.meta_u64("draft.draft_vocab_size", 0));
    d.block_size = static_cast<int64_t>(c.meta_u64("draft.block_size", 0));
    d.mask_token_id = static_cast<int64_t>(c.meta_u64("draft.mask_token_id", 0));
    d.markov_rank = static_cast<int64_t>(c.meta_u64("draft.markov_rank", 0));
    d.context_window = static_cast<int64_t>(c.meta_u64("draft.context_window", 0));
    d.rms_norm_eps = c.meta_f64("draft.rms_norm_eps", 1e-6);
    d.rope_theta = c.meta_f64("draft.rope_theta", 10000.0);
    d.markov_head_type = c.meta_string("draft.markov_head_type", "vanilla");
    d.enable_confidence_head = c.meta_bool("draft.enable_confidence_head", false);
    d.confidence_head_with_markov = c.meta_bool("draft.confidence_head_with_markov", true);
    d.sample_from_anchor = c.meta_bool("draft.sample_from_anchor", true);
    d.fc_tensor = c.meta_string("draft.fc_tensor", "");
    d.fc_split = static_cast<int64_t>(c.meta_u64("draft.fc_split", 0));
    d.target_layer_ids.clear();
    const std::string ids = c.meta_string("draft.target_layer_ids", "");
    size_t pos = 0;
    while (pos < ids.size()) {
        size_t comma = ids.find(',', pos);
        const std::string tok = ids.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) d.target_layer_ids.push_back(static_cast<int32_t>(std::strtol(tok.c_str(), nullptr, 10)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (d.hidden_size <= 0 || d.intermediate_size <= 0 || d.num_layers <= 0 || d.num_heads <= 0 ||
        d.num_kv_heads <= 0 || d.head_dim <= 0 || d.vocab_size <= 0 || d.draft_vocab_size <= 0 ||
        d.block_size <= 0 || d.target_layer_ids.empty() || d.fc_tensor.empty() || d.fc_split <= 0) {
        return Status::error(StatusCode::VerifyFailed, "draft .loom missing required draft.* META fields");
    }
    if (d.fc_split != static_cast<int64_t>(d.target_layer_ids.size())) {
        return Status::error(StatusCode::VerifyFailed, "draft.fc_split must equal len(draft.target_layer_ids)");
    }
    if (d.markov_head_type != "vanilla") {
        return Status::error(StatusCode::Unsupported,
                             "DSpark markov_head_type '" + d.markov_head_type + "' not supported yet (vanilla only)");
    }
    if (!d.sample_from_anchor) {
        return Status::error(StatusCode::Unsupported, "DSpark sample_from_anchor=false not supported yet");
    }
    const int64_t needed_pad = std::max<int64_t>(d.block_size, d.block_size + 1);
    d.lm_head_pad_m = std::max<int64_t>(16, ((needed_pad + 15) / 16) * 16);
    return Status::ok();
}

const WeightTensor* find_weight_any(const WeightStore& weights, const std::string& base, std::string* actual = nullptr) {
    auto try_one = [&](const std::string& n) -> const WeightTensor* {
        const WeightTensor* wt = weights.find(n);
        if (wt && actual) *actual = n;
        return wt;
    };
    if (const WeightTensor* wt = try_one(base)) return wt;
    if (base.rfind("model.", 0) != 0) return try_one("model." + base);
    return try_one(base.substr(6));
}

struct DraftGraphIo {
    GraphBuilder& gb;
    std::vector<InputBind>& binds;
    uint32_t next_in = 0;

    Status bind_in(const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    }

    Status bind_weight(const WeightStore& weights, const std::string& base, uint32_t& tid) {
        std::string actual;
        const WeightTensor* wt = find_weight_any(weights, base, &actual);
        if (!wt) return Status::error(StatusCode::NotFound, "missing draft/target weight tensor: " + base);
        return bind_in(base, wt->desc, wt->device_ptr, tid);
    }

    Status linear(const WeightStore& weights, const LoomContainer* loom_c,
                  uint32_t x_tid, const std::string& base_name, uint32_t& out_tid) {
        std::string actual;
        const WeightTensor* wt = find_weight_any(weights, base_name, &actual);
        if (!wt) return Status::error(StatusCode::NotFound, "missing draft/target weight tensor: " + base_name);
        uint32_t w_tid = 0;
        if (Status st = bind_weight(weights, base_name, w_tid); !st) return st;
        std::vector<uint32_t> out;
        if (wt->desc.dtype == DType::INT4_SYM_G) {
            if (!loom_c) {
                return Status::error(StatusCode::VerifyFailed, "INT4 weight requires .loom QMET: " + base_name);
            }
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(actual);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT4 weight: " + actual);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_weight(weights, qe->scale_tensor, ws_tid); !st) return st;
            const int64_t wg = static_cast<int64_t>(qe->group_size);
            const int64_t k_dim = wt->desc.dims[wt->desc.rank - 1];
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            const int64_t ag = (rb == 128 && wg == k_dim) ? 0 : (rb == 128 ? 128 : 32);
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("group_size", wg);
            qa.set("act_group_size", ag);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i4_w4a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, out); !st) return st;
        } else if (wt->desc.dtype == DType::INT8) {
            if (!loom_c) {
                return Status::error(StatusCode::VerifyFailed, "INT8 weight requires .loom QMET: " + base_name);
            }
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(actual);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT8 weight: " + actual);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_weight(weights, qe->scale_tensor, ws_tid); !st) return st;
            AttrMap qa;
            qa.set("trans_b", true);
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, out); !st) return st;
        } else {
            AttrMap la;
            la.set("trans_b", true);
            if (Status st = gb.add_node("core", "linear", {x_tid, w_tid}, 1, la, {}, out); !st) return st;
        }
        out_tid = out[0];
        return Status::ok();
    }

    bool can_fuse_i8(const WeightStore& weights, const LoomContainer* loom_c,
                     const std::string& base_name, std::string* out_actual = nullptr,
                     std::string* out_scale = nullptr) const {
        if (!loom_c) return false;
        std::string actual;
        const WeightTensor* wt = find_weight_any(weights, base_name, &actual);
        if (!wt || wt->desc.dtype != DType::INT8) return false;
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(actual);
        if (!qe || qe->scale_tensor.empty()) return false;
        if (out_actual) *out_actual = actual;
        if (out_scale) *out_scale = qe->scale_tensor;
        return true;
    }

    Status qkv(const WeightStore& weights, const LoomContainer* loom_c, uint32_t x_tid,
               const std::string& q_name, const std::string& k_name, const std::string& v_name,
               uint32_t& q_out, uint32_t& k_out, uint32_t& v_out) {
        std::string qs, ks, vs;
        if (can_fuse_i8(weights, loom_c, q_name, nullptr, &qs) &&
            can_fuse_i8(weights, loom_c, k_name, nullptr, &ks) &&
            can_fuse_i8(weights, loom_c, v_name, nullptr, &vs)) {
            uint32_t wq=0, wsq=0, wk=0, wsk=0, wv=0, wsv=0;
            if (Status st = bind_weight(weights, q_name, wq); !st) return st;
            if (Status st = bind_weight(weights, qs, wsq); !st) return st;
            if (Status st = bind_weight(weights, k_name, wk); !st) return st;
            if (Status st = bind_weight(weights, ks, wsk); !st) return st;
            if (Status st = bind_weight(weights, v_name, wv); !st) return st;
            if (Status st = bind_weight(weights, vs, wsv); !st) return st;
            std::vector<uint32_t> outs;
            if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv",
                                        {x_tid, wq, wsq, wk, wsk, wv, wsv}, 3, AttrMap{}, {}, outs); !st) return st;
            q_out = outs[0];
            k_out = outs[1];
            v_out = outs[2];
            return Status::ok();
        }
        if (Status st = linear(weights, loom_c, x_tid, q_name, q_out); !st) return st;
        if (Status st = linear(weights, loom_c, x_tid, k_name, k_out); !st) return st;
        return linear(weights, loom_c, x_tid, v_name, v_out);
    }

    Status gu_silu(const WeightStore& weights, const LoomContainer* loom_c, uint32_t x_tid,
                   const std::string& g_name, const std::string& u_name, uint32_t& out_tid) {
        std::string gs, us;
        if (can_fuse_i8(weights, loom_c, g_name, nullptr, &gs) &&
            can_fuse_i8(weights, loom_c, u_name, nullptr, &us)) {
            uint32_t wg=0, wsg=0, wu=0, wsu=0;
            if (Status st = bind_weight(weights, g_name, wg); !st) return st;
            if (Status st = bind_weight(weights, gs, wsg); !st) return st;
            if (Status st = bind_weight(weights, u_name, wu); !st) return st;
            if (Status st = bind_weight(weights, us, wsu); !st) return st;
            std::vector<uint32_t> outs;
            if (Status st = gb.add_node("core", "linear_i8_w8a8_gu_silu",
                                        {x_tid, wg, wsg, wu, wsu}, 1, AttrMap{}, {}, outs); !st) return st;
            out_tid = outs[0];
            return Status::ok();
        }
        uint32_t gate = 0, up = 0;
        if (Status st = linear(weights, loom_c, x_tid, g_name, gate); !st) return st;
        if (Status st = linear(weights, loom_c, x_tid, u_name, up); !st) return st;
        std::vector<uint32_t> sm_out;
        if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, sm_out); !st) return st;
        out_tid = sm_out[0];
        return Status::ok();
    }

    Status rmsnorm(const WeightStore& weights, uint32_t x_tid, const std::string& base_name,
                   double eps, uint32_t& out_tid) {
        uint32_t w_tid = 0;
        if (Status st = bind_weight(weights, base_name, w_tid); !st) return st;
        AttrMap a;
        a.set("eps", eps);
        std::vector<uint32_t> out;
        if (Status st = gb.add_node("core", "rmsnorm", {x_tid, w_tid}, 1, a, {}, out); !st) return st;
        out_tid = out[0];
        return Status::ok();
    }

    Status reshape(uint32_t x_tid, const std::vector<int64_t>& shape, uint32_t& out_tid) {
        AttrMap a;
        a.set("shape", shape);
        std::vector<uint32_t> out;
        if (Status st = gb.add_node("core", "reshape", {x_tid}, 1, a, {}, out); !st) return st;
        out_tid = out[0];
        return Status::ok();
    }
};

Status build_draft_context_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg, const DSparkConfig& dcfg,
                                 const WeightStore& draft_w, const LoomContainer* draft_loom,
                                 KvCache& draft_kv, int64_t M, uint32_t rope_rows,
                                 const std::vector<void*>& tap_ptrs,
                                 void* safe_pos_ptr, void* append_pos_ptr,
                                 void* cos_ptr, void* sin_ptr,
                                 Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t n_taps = static_cast<int64_t>(tap_ptrs.size());
    if (n_taps != dcfg.fc_split) return Status::error(StatusCode::Internal, "draft tap count mismatch");
    const int64_t H = target_cfg.hidden_size;
    std::vector<uint32_t> tap_tids(static_cast<size_t>(n_taps));
    for (int64_t t = 0; t < n_taps; ++t) {
        if (Status st = io.bind_in("tap" + std::to_string(t), TensorDesc::make_dense(DType::BF16, {M, H}),
                                   tap_ptrs[static_cast<size_t>(t)], tap_tids[static_cast<size_t>(t)]); !st) {
            return st;
        }
    }
    uint32_t pos_tid = 0, append_pos_tid = 0, cos_tid = 0, sin_tid = 0;
    if (Status st = io.bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {M}), safe_pos_ptr, pos_tid); !st) return st;
    if (Status st = io.bind_in("append_pos_ids", TensorDesc::make_dense(DType::INT32, {M}), append_pos_ptr, append_pos_tid); !st) return st;
    if (Status st = io.bind_in("cos", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               cos_ptr, cos_tid); !st) return st;
    if (Status st = io.bind_in("sin", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               sin_ptr, sin_tid); !st) return st;

    std::vector<uint32_t> kc_tids(static_cast<size_t>(dcfg.num_layers));
    std::vector<uint32_t> vc_tids(static_cast<size_t>(dcfg.num_layers));
    const TensorDesc kv_desc = draft_kv.kv_desc();
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        if (Status st = io.bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, draft_kv.layer_k(static_cast<uint32_t>(l)),
                                   kc_tids[static_cast<size_t>(l)]); !st) return st;
        if (Status st = io.bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, draft_kv.layer_v(static_cast<uint32_t>(l)),
                                   vc_tids[static_cast<size_t>(l)]); !st) return st;
    }

    uint32_t acc = 0;
    for (int64_t t = 0; t < n_taps; ++t) {
        uint32_t part = 0;
        const std::string fc_name = dcfg.fc_tensor + "." + std::to_string(t);
        if (Status st = io.linear(draft_w, draft_loom, tap_tids[static_cast<size_t>(t)], fc_name, part); !st) return st;
        if (t == 0) {
            acc = part;
        } else {
            AttrMap aa;
            std::vector<uint32_t> sum;
            if (Status st = gb.add_node("core", "add", {acc, part}, 1, aa, {}, sum); !st) return st;
            acc = sum[0];
        }
    }
    uint32_t g = 0;
    if (Status st = io.rmsnorm(draft_w, acc, "hidden_norm.weight", dcfg.rms_norm_eps, g); !st) return st;

    AttrMap rope_attrs;
    rope_attrs.set("head_dim", dcfg.head_dim);
    rope_attrs.set("interleaved", false);
    const std::vector<int64_t> kv_shape = {M, dcfg.num_kv_heads, dcfg.head_dim};
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".self_attn.";
        uint32_t k_raw = 0, v_raw = 0;
        if (Status st = io.linear(draft_w, draft_loom, g, p + "k_proj.weight", k_raw); !st) return st;
        if (Status st = io.linear(draft_w, draft_loom, g, p + "v_proj.weight", v_raw); !st) return st;
        uint32_t k3 = 0, v3 = 0;
        if (Status st = io.reshape(k_raw, kv_shape, k3); !st) return st;
        if (Status st = io.reshape(v_raw, kv_shape, v3); !st) return st;
        uint32_t k_norm = 0;
        if (Status st = io.rmsnorm(draft_w, k3, p + "k_norm.weight", dcfg.rms_norm_eps, k_norm); !st) return st;
        std::vector<uint32_t> rope_out;
        if (Status st = gb.add_node("core", "rope", {k_norm, k_norm, cos_tid, sin_tid, pos_tid}, 2, rope_attrs, {}, rope_out); !st) return st;
        const uint32_t k_rope = rope_out[1];
        std::vector<uint32_t> kv_out;
        if (Status st = gb.add_node("core", "kv_append",
                                    {k_rope, v3, kc_tids[static_cast<size_t>(l)], vc_tids[static_cast<size_t>(l)], append_pos_tid},
                                    0, AttrMap{}, {}, kv_out); !st) return st;
    }
    if (Status st = gb.mark_output(g, "ctx_out"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_draft_block_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg, const DSparkConfig& dcfg,
                               const WeightStore& draft_w, const LoomContainer* draft_loom,
                               const WeightStore& target_w,
                               KvCache& draft_kv, uint32_t rope_rows,
                               void* block_tok_ptr, void* block_abs_pos_ptr, void* block_store_pos_ptr,
                               void* block_seq_ptr, void* cos_ptr, void* sin_ptr,
                               Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t B = dcfg.block_size;
    const bool own_embed = find_weight_any(draft_w, "embed_tokens.weight") != nullptr;
    if (!own_embed && dcfg.hidden_size != static_cast<int64_t>(target_cfg.hidden_size)) {
        return Status::error(StatusCode::Unsupported, "shared target embedding requires draft hidden_size == target hidden_size");
    }
    uint32_t cos_tid = 0, sin_tid = 0, tok_tid = 0, pos_tid = 0, store_tid = 0, seq_tid = 0;
    if (Status st = io.bind_in("cos", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               cos_ptr, cos_tid); !st) return st;
    if (Status st = io.bind_in("sin", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               sin_ptr, sin_tid); !st) return st;
    if (Status st = io.bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {B}), block_tok_ptr, tok_tid); !st) return st;
    if (Status st = io.bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {B}), block_abs_pos_ptr, pos_tid); !st) return st;
    if (Status st = io.bind_in("store_pos_ids", TensorDesc::make_dense(DType::INT32, {B}), block_store_pos_ptr, store_tid); !st) return st;
    if (Status st = io.bind_in("block_seq_len", TensorDesc::make_dense(DType::INT32, {1}), block_seq_ptr, seq_tid); !st) return st;
    std::vector<uint32_t> kc_tids(static_cast<size_t>(dcfg.num_layers));
    std::vector<uint32_t> vc_tids(static_cast<size_t>(dcfg.num_layers));
    const TensorDesc kv_desc = draft_kv.kv_desc();
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        if (Status st = io.bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, draft_kv.layer_k(static_cast<uint32_t>(l)),
                                   kc_tids[static_cast<size_t>(l)]); !st) return st;
        if (Status st = io.bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, draft_kv.layer_v(static_cast<uint32_t>(l)),
                                   vc_tids[static_cast<size_t>(l)]); !st) return st;
    }
    uint32_t w_emb = 0;
    if (own_embed) {
        if (Status st = io.bind_weight(draft_w, "embed_tokens.weight", w_emb); !st) return st;
    } else {
        if (Status st = io.bind_weight(target_w, "model.embed_tokens.weight", w_emb); !st) return st;
    }
    std::vector<uint32_t> emb_out;
    if (Status st = gb.add_node("core", "embedding", {w_emb, tok_tid}, 1, AttrMap{}, {}, emb_out); !st) return st;
    uint32_t x = emb_out[0];

    AttrMap rope_attrs, sdpa_attrs;
    rope_attrs.set("head_dim", dcfg.head_dim);
    rope_attrs.set("interleaved", false);
    sdpa_attrs.set("scale", 0.0);
    sdpa_attrs.set("causal", false);

    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        uint32_t xn = 0;
        if (Status st = io.rmsnorm(draft_w, x, p + "input_layernorm.weight", dcfg.rms_norm_eps, xn); !st) return st;
        uint32_t q_raw = 0, k_raw = 0, v_raw = 0;
        if (Status st = io.qkv(draft_w, draft_loom, xn,
                               p + "self_attn.q_proj.weight",
                               p + "self_attn.k_proj.weight",
                               p + "self_attn.v_proj.weight",
                               q_raw, k_raw, v_raw); !st) return st;
        uint32_t q3 = 0, k3 = 0, v3 = 0;
        if (Status st = io.reshape(q_raw, std::vector<int64_t>{B, dcfg.num_heads, dcfg.head_dim}, q3); !st) return st;
        if (Status st = io.reshape(k_raw, std::vector<int64_t>{B, dcfg.num_kv_heads, dcfg.head_dim}, k3); !st) return st;
        if (Status st = io.reshape(v_raw, std::vector<int64_t>{B, dcfg.num_kv_heads, dcfg.head_dim}, v3); !st) return st;
        uint32_t q_n = 0, k_n = 0;
        if (Status st = io.rmsnorm(draft_w, q3, p + "self_attn.q_norm.weight", dcfg.rms_norm_eps, q_n); !st) return st;
        if (Status st = io.rmsnorm(draft_w, k3, p + "self_attn.k_norm.weight", dcfg.rms_norm_eps, k_n); !st) return st;
        uint32_t q_rot = 0, k_rot = 0;
        {
            std::vector<uint32_t> rope_out;
            if (Status st = gb.add_node("core", "rope", {q_n, k_n, cos_tid, sin_tid, pos_tid}, 2, rope_attrs, {}, rope_out); !st) return st;
            q_rot = rope_out[0];
            k_rot = rope_out[1];
        }
        {
            std::vector<uint32_t> kv_out;
            if (Status st = gb.add_node("core", "kv_append",
                                        {k_rot, v3, kc_tids[static_cast<size_t>(l)], vc_tids[static_cast<size_t>(l)], store_tid},
                                        0, AttrMap{}, {}, kv_out); !st) return st;
        }
        std::vector<uint32_t> attn_out;
        if (Status st = gb.add_node("core", "sdpa", {q_rot, kc_tids[static_cast<size_t>(l)],
                                                     vc_tids[static_cast<size_t>(l)], seq_tid},
                                    1, sdpa_attrs, {}, attn_out); !st) return st;
        uint32_t attn_flat = 0, o_proj = 0, x_o = 0;
        if (Status st = io.reshape(attn_out[0], std::vector<int64_t>{B, dcfg.num_heads * dcfg.head_dim}, attn_flat); !st) return st;
        if (Status st = io.linear(draft_w, draft_loom, attn_flat, p + "self_attn.o_proj.weight", o_proj); !st) return st;
        std::vector<uint32_t> add_out;
        if (Status st = gb.add_node("core", "add", {x, o_proj}, 1, AttrMap{}, {}, add_out); !st) return st;
        x_o = add_out[0];
        uint32_t xn2 = 0;
        if (Status st = io.rmsnorm(draft_w, x_o, p + "post_attention_layernorm.weight", dcfg.rms_norm_eps, xn2); !st) return st;
        uint32_t mlp_act = 0;
        if (Status st = io.gu_silu(draft_w, draft_loom, xn2,
                                   p + "mlp.gate_proj.weight",
                                   p + "mlp.up_proj.weight", mlp_act); !st) return st;
        uint32_t down = 0;
        if (Status st = io.linear(draft_w, draft_loom, mlp_act, p + "mlp.down_proj.weight", down); !st) return st;
        std::vector<uint32_t> add2;
        if (Status st = gb.add_node("core", "add", {x_o, down}, 1, AttrMap{}, {}, add2); !st) return st;
        x = add2[0];
    }
    uint32_t hn = 0;
    if (Status st = io.rmsnorm(draft_w, x, "norm.weight", dcfg.rms_norm_eps, hn); !st) return st;
    if (Status st = gb.mark_output(hn, "hidden"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_lmhead_pad_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg, const DSparkConfig& dcfg,
                              const WeightStore& norm_w, const WeightStore& head_w, const LoomContainer* head_loom,
                              bool apply_norm, void* hidden_ptr,
                              Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    uint32_t h_tid = 0;
    if (Status st = io.bind_in("hidden_pad", TensorDesc::make_dense(DType::BF16, {dcfg.lm_head_pad_m, dcfg.hidden_size}),
                               hidden_ptr, h_tid); !st) return st;
    uint32_t x_tid = h_tid;
    if (apply_norm) {
        if (Status st = io.rmsnorm(norm_w, h_tid, "model.norm.weight", target_cfg.rms_norm_eps, x_tid); !st) return st;
    }
    const std::string lm_name = target_cfg.tie_word_embeddings ? "model.embed_tokens.weight" : "lm_head.weight";
    uint32_t logits = 0;
    if (Status st = io.linear(head_w, head_loom, x_tid, lm_name, logits); !st) return st;
    if (Status st = gb.mark_output(logits, "logits"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_draft_markov_step_graph(const OpsetRegistry& opset, const DSparkConfig& dcfg,
                                     const WeightStore& draft_w, const LoomContainer* draft_loom,
                                     void* base_row_ptr, void* prev_id_ptr, void* hidden_row_ptr,
                                     bool emit_confidence,
                                     Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    if (dcfg.markov_rank <= 0) return Status::error(StatusCode::InvalidArg, "markov_rank must be > 0");
    uint32_t prev_tid = 0, base_tid = 0, hidden_tid = 0;
    if (Status st = io.bind_in("prev_token_id", TensorDesc::make_dense(DType::INT32, {1}), prev_id_ptr, prev_tid); !st) return st;
    if (Status st = io.bind_in("base_logits", TensorDesc::make_dense(DType::BF16, {1, dcfg.draft_vocab_size}),
                               base_row_ptr, base_tid); !st) return st;
    if (emit_confidence && dcfg.enable_confidence_head) {
        if (Status st = io.bind_in("hidden_row", TensorDesc::make_dense(DType::BF16, {1, dcfg.hidden_size}),
                                   hidden_row_ptr, hidden_tid); !st) return st;
    }
    uint32_t w1_tid = 0;
    if (Status st = io.bind_weight(draft_w, "markov_head.markov_w1.weight", w1_tid); !st) return st;
    std::vector<uint32_t> emb_out;
    if (Status st = gb.add_node("core", "embedding", {w1_tid, prev_tid}, 1, AttrMap{}, {}, emb_out); !st) return st;
    uint32_t bias_tid = 0;
    if (Status st = io.linear(draft_w, draft_loom, emb_out[0], "markov_head.markov_w2.weight", bias_tid); !st) return st;
    std::vector<uint32_t> sum_out;
    if (Status st = gb.add_node("core", "add", {base_tid, bias_tid}, 1, AttrMap{}, {}, sum_out); !st) return st;
    if (Status st = gb.mark_output(sum_out[0], "logits"); !st) return st;

    if (emit_confidence && dcfg.enable_confidence_head) {
        uint32_t conf = 0;
        if (dcfg.confidence_head_with_markov && dcfg.markov_rank > 0 &&
            find_weight_any(draft_w, "confidence_head.proj_h.weight") != nullptr) {
            uint32_t ch = 0, cm = 0;
            if (Status st = io.linear(draft_w, draft_loom, hidden_tid, "confidence_head.proj_h.weight", ch); !st) return st;
            if (Status st = io.linear(draft_w, draft_loom, emb_out[0], "confidence_head.proj_m.weight", cm); !st) return st;
            std::vector<uint32_t> sum_c;
            if (Status st = gb.add_node("core", "add", {ch, cm}, 1, AttrMap{}, {}, sum_c); !st) return st;
            conf = sum_c[0];
        } else {
            if (Status st = io.linear(draft_w, draft_loom, hidden_tid, "confidence_head.proj.weight", conf); !st) return st;
        }
        // Confidence bias is a scalar [1]; bind its storage as a [1,1] tensor and add elementwise.
        if (const WeightTensor* bias_w = find_weight_any(draft_w, "confidence_head.proj.bias")) {
            uint32_t b_tid = 0;
            if (Status st = io.bind_in("confidence_bias", TensorDesc::make_dense(bias_w->desc.dtype, {1, 1}),
                                       bias_w->device_ptr, b_tid); !st) return st;
            std::vector<uint32_t> with_bias;
            if (Status st = gb.add_node("core", "add", {conf, b_tid}, 1, AttrMap{}, {}, with_bias); !st) return st;
            conf = with_bias[0];
        }
        if (Status st = gb.mark_output(conf, "confidence_raw"); !st) return st;
    }
    return gb.finalize(out_graph);
}

bool prefix_cache_save(const std::string& path, const KvCache& kv, const ModelConfig& cfg,
                       const KvCache* draft_kv, const DSparkConfig* dcfg, uint32_t draft_ctx_len,
                       const std::vector<int32_t>& prompt_ids, const std::vector<uint16_t>& h_logits) {
    if (path.empty() || prompt_ids.empty()) return true;
    if (kv.is_int8()) {
        std::fprintf(stderr, "[loom_run] prefix cache save unsupported for int8 target KV cache\n");
        return false;
    }
    struct Header {
        char magic[8];
        uint32_t version;
        uint32_t dtype;
        uint32_t target_layers, target_kv_heads, target_head_dim, target_hidden, vocab, target_align;
        uint32_t draft_layers, draft_kv_heads, draft_head_dim, draft_hidden, draft_vocab;
        uint32_t prefix_len, draft_ctx_len;
        uint32_t reserved0, reserved1;
    } hdr{};
    std::memcpy(hdr.magic, "LOOMKV01", 8);
    hdr.version = 1;
    hdr.dtype = static_cast<uint32_t>(cfg.dtype);
    hdr.target_layers = cfg.num_hidden_layers;
    hdr.target_kv_heads = cfg.num_key_value_heads;
    hdr.target_head_dim = cfg.head_dim;
    hdr.target_hidden = cfg.hidden_size;
    hdr.vocab = cfg.vocab_size;
    hdr.target_align = kv.config().max_seq_len;
    hdr.prefix_len = static_cast<uint32_t>(prompt_ids.size());
    if (draft_kv && dcfg) {
        hdr.draft_layers = static_cast<uint32_t>(dcfg->num_layers);
        hdr.draft_kv_heads = static_cast<uint32_t>(dcfg->num_kv_heads);
        hdr.draft_head_dim = static_cast<uint32_t>(dcfg->head_dim);
        hdr.draft_hidden = static_cast<uint32_t>(dcfg->hidden_size);
        hdr.draft_vocab = static_cast<uint32_t>(dcfg->draft_vocab_size);
        hdr.draft_ctx_len = draft_ctx_len;
    }
    const size_t elem = dtype_size_bytes(cfg.dtype);
    const size_t t_row = static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim) * elem;
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(prompt_ids.data()),
              static_cast<std::streamsize>(prompt_ids.size() * sizeof(int32_t)));
    out.write(reinterpret_cast<const char*>(h_logits.data()),
              static_cast<std::streamsize>(h_logits.size() * sizeof(uint16_t)));
    std::vector<uint8_t> layer_buf;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const size_t bytes = static_cast<size_t>(prompt_ids.size()) * t_row;
        layer_buf.resize(bytes);
        if (hipMemcpy(layer_buf.data(), kv.layer_k(l), bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            out.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
        out.write(reinterpret_cast<const char*>(layer_buf.data()), static_cast<std::streamsize>(bytes));
        if (hipMemcpy(layer_buf.data(), kv.layer_v(l), bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            out.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
        out.write(reinterpret_cast<const char*>(layer_buf.data()), static_cast<std::streamsize>(bytes));
    }
    if (draft_kv && dcfg && hdr.draft_ctx_len > 0) {
        const size_t d_row = static_cast<size_t>(dcfg->num_kv_heads) * static_cast<size_t>(dcfg->head_dim) * 2u;
        const size_t bytes = static_cast<size_t>(hdr.draft_ctx_len) * d_row;
        layer_buf.resize(bytes);
        for (int64_t l = 0; l < dcfg->num_layers; ++l) {
            if (hipMemcpy(layer_buf.data(), draft_kv->layer_k(static_cast<uint32_t>(l)), bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                out.close();
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return false;
            }
            out.write(reinterpret_cast<const char*>(layer_buf.data()), static_cast<std::streamsize>(bytes));
            if (hipMemcpy(layer_buf.data(), draft_kv->layer_v(static_cast<uint32_t>(l)), bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                out.close();
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return false;
            }
            out.write(reinterpret_cast<const char*>(layer_buf.data()), static_cast<std::streamsize>(bytes));
        }
    }
    out.close();
    if (!out) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmp, path, ec);
    }
    return !ec;
}

bool prefix_cache_load(const std::string& path, KvCache& kv, const ModelConfig& cfg,
                       KvCache* draft_kv, const DSparkConfig* dcfg, int64_t draft_window_eff,
                       const std::vector<int32_t>& prompt_ids, std::vector<uint16_t>& h_logits,
                       int64_t& hit_len_out, int64_t& draft_ctx_len_out) {
    hit_len_out = 0;
    draft_ctx_len_out = 0;
    if (path.empty() || prompt_ids.empty()) return false;
    if (kv.is_int8()) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    struct Header {
        char magic[8];
        uint32_t version;
        uint32_t dtype;
        uint32_t target_layers, target_kv_heads, target_head_dim, target_hidden, vocab, target_align;
        uint32_t draft_layers, draft_kv_heads, draft_head_dim, draft_hidden, draft_vocab;
        uint32_t prefix_len, draft_ctx_len;
        uint32_t reserved0, reserved1;
    } hdr{};
    if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, "LOOMKV01", 8) != 0 || hdr.version != 1) return false;
    if (hdr.dtype != static_cast<uint32_t>(cfg.dtype) ||
        hdr.target_layers != cfg.num_hidden_layers ||
        hdr.target_kv_heads != cfg.num_key_value_heads ||
        hdr.target_head_dim != cfg.head_dim ||
        hdr.target_hidden != cfg.hidden_size ||
        hdr.vocab != cfg.vocab_size) {
        return false;
    }
    if (dcfg && draft_kv) {
        if (hdr.draft_layers != static_cast<uint32_t>(dcfg->num_layers) ||
            hdr.draft_kv_heads != static_cast<uint32_t>(dcfg->num_kv_heads) ||
            hdr.draft_head_dim != static_cast<uint32_t>(dcfg->head_dim) ||
            hdr.draft_hidden != static_cast<uint32_t>(dcfg->hidden_size) ||
            hdr.draft_vocab != static_cast<uint32_t>(dcfg->draft_vocab_size)) {
            return false;
        }
    }
    if (hdr.prefix_len == 0 || hdr.prefix_len > static_cast<uint32_t>(prompt_ids.size())) return false;
    std::vector<int32_t> ids(hdr.prefix_len);
    if (!in.read(reinterpret_cast<char*>(ids.data()),
                 static_cast<std::streamsize>(ids.size() * sizeof(int32_t)))) return false;
    if (!std::equal(ids.begin(), ids.end(), prompt_ids.begin())) return false;
    const int64_t expected_dcover = dcfg ? std::min<int64_t>(hdr.prefix_len, draft_window_eff) : 0;
    if (dcfg && static_cast<int64_t>(hdr.draft_ctx_len) != expected_dcover) {
        return false;
    }
    if (!in.read(reinterpret_cast<char*>(h_logits.data()),
                 static_cast<std::streamsize>(h_logits.size() * sizeof(uint16_t)))) return false;
    const size_t elem = dtype_size_bytes(cfg.dtype);
    const size_t t_row = static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim) * elem;
    std::vector<uint8_t> layer_buf;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const size_t bytes = static_cast<size_t>(hdr.prefix_len) * t_row;
        layer_buf.resize(bytes);
        if (!in.read(reinterpret_cast<char*>(layer_buf.data()), static_cast<std::streamsize>(bytes))) return false;
        if (hipMemcpy(kv.layer_k(l), layer_buf.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        if (!in.read(reinterpret_cast<char*>(layer_buf.data()), static_cast<std::streamsize>(bytes))) return false;
        if (hipMemcpy(kv.layer_v(l), layer_buf.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
    }
    if (draft_kv && dcfg) {
        const size_t d_row = static_cast<size_t>(dcfg->num_kv_heads) * static_cast<size_t>(dcfg->head_dim) * 2u;
        const uint32_t rows = hdr.draft_ctx_len;
        if (rows > 0) {
            const size_t bytes = static_cast<size_t>(rows) * d_row;
            layer_buf.resize(bytes);
            for (int64_t l = 0; l < dcfg->num_layers; ++l) {
                if (!in.read(reinterpret_cast<char*>(layer_buf.data()), static_cast<std::streamsize>(bytes))) return false;
                if (hipMemcpy(draft_kv->layer_k(static_cast<uint32_t>(l)), layer_buf.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
                if (!in.read(reinterpret_cast<char*>(layer_buf.data()), static_cast<std::streamsize>(bytes))) return false;
                if (hipMemcpy(draft_kv->layer_v(static_cast<uint32_t>(l)), layer_buf.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
            }
        }
    }
    hit_len_out = static_cast<int64_t>(hdr.prefix_len);
    draft_ctx_len_out = static_cast<int64_t>(hdr.draft_ctx_len);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir = "MiniCPM5-Raw";
    std::string draft_model_path;
    std::string vision_path;
    std::string kv_dtype_str = "bf16";
    std::string prompt_csv = "0";
    std::string prompt_text;
    bool prompt_text_set = false;
    std::string dump_logits_path;
    int max_new = 32;
    int32_t act_group = -1; // -1 = auto from QMET (rot+g32->128, rot+pc->0, unrot->32)
    int32_t draft_window_cli = -1; // -1 auto (meta or default 4096), 0 unlimited, >0 explicit tokens
    int32_t draft_cap_cli = -1;    // -1 = full block_size, else max proposals per round (1..block_size)
    double conf_threshold = 0.0;   // >0 enables DSpark confidence-scheduled proposal truncation
    std::string prefix_cache_path;
    uint32_t max_seq = 4096;
    uint32_t chunk_size = 128;
    bool ignore_eos = false;
    bool do_profile = false;
    double temperature_cli = 0.0; // default greedy (previous behavior)
    bool temperature_set = false;
    int32_t top_k_cli = 0;
    bool top_k_set = false;
    double top_p_cli = 1.0;
    bool top_p_set = false;
    double min_p_cli = 0.0;
    bool min_p_set = false;
    double repeat_penalty_cli = 1.0;
    uint64_t seed_cli = 0x4C4F4F4DULL;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--draft" && i + 1 < argc) draft_model_path = argv[++i];
        else if (a == "--draft-window" && i + 1 < argc) draft_window_cli = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--draft-cap" && i + 1 < argc) draft_cap_cli = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--conf-threshold" && i + 1 < argc) conf_threshold = std::strtod(argv[++i], nullptr);
        else if (a == "--prefix-cache" && i + 1 < argc) prefix_cache_path = argv[++i];
        else if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
        else if (a == "--kv-dtype" && i + 1 < argc) kv_dtype_str = argv[++i];
        else if (a == "--act-group" && i + 1 < argc) act_group = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) { prompt_text = argv[++i]; prompt_text_set = true; }
        else if (a == "--max-new" && i + 1 < argc) max_new = std::max(1, static_cast<int>(std::strtol(argv[++i], nullptr, 10)));
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::max<uint32_t>(64, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        else if (a == "--chunk-size" && i + 1 < argc) chunk_size = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--temperature" && i + 1 < argc) { temperature_cli = std::strtod(argv[++i], nullptr); temperature_set = true; }
        else if (a == "--top-k" && i + 1 < argc) { top_k_cli = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10)); top_k_set = true; }
        else if (a == "--top-p" && i + 1 < argc) { top_p_cli = std::strtod(argv[++i], nullptr); top_p_set = true; }
        else if (a == "--min-p" && i + 1 < argc) { min_p_cli = std::strtod(argv[++i], nullptr); min_p_set = true; }
        else if (a == "--repeat-penalty" && i + 1 < argc) repeat_penalty_cli = std::strtod(argv[++i], nullptr);
        else if (a == "--seed" && i + 1 < argc) seed_cli = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--profile") do_profile = true;
    }

    // Sampling options imply temperature 1.0 unless --temperature was given.
    if ((top_k_set || top_p_set || min_p_set) && !temperature_set) temperature_cli = 1.0;
    SamplerConfig sampler_cfg;
    sampler_cfg.temperature = temperature_cli;
    sampler_cfg.top_k = top_k_cli;
    sampler_cfg.top_p = top_p_cli;
    sampler_cfg.min_p = min_p_cli;
    sampler_cfg.repetition_penalty = repeat_penalty_cli;
    sampler_cfg.seed = seed_cli;
    Sampler sampler(sampler_cfg);
    if (Status st = sampler.validate_config(); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return 2;
    }
    const bool sampling_requested =
        temperature_cli > 0.0 || top_k_cli > 0 || top_p_cli < 1.0 || min_p_cli > 0.0 ||
        repeat_penalty_cli != 1.0;

    const int dev = select_gfx1201_device();
    if (dev < 0 || !hip_ok(hipSetDevice(dev), "hipSetDevice")) return 1;

    ModelConfig cfg;
    const auto t_load0 = std::chrono::steady_clock::now();
    std::unique_ptr<SafetensorsLoader> st_weights;
    std::unique_ptr<LoomContainer> loom_weights;
    const WeightStore* weights_ptr = nullptr;

    if (std::filesystem::is_regular_file(model_dir)) {
        loom_weights = std::make_unique<LoomContainer>();
        if (Status st = LoomContainer::open_and_load_file(model_dir, *loom_weights); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return 1;
        }
        if (Status st = loom_weights->to_model_config(cfg); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return 1;
        }
        weights_ptr = loom_weights.get();
        if (!vision_path.empty()) {
            LoomContainer vloom;
            if (Status st = LoomContainer::open_file(vision_path, vloom); !st) {
                std::fprintf(stderr, "[loom_run] vision open failed: %s\n", st.message.c_str());
                return 1;
            }
            if (Status st = vloom.validate_companion(*loom_weights); !st) {
                std::fprintf(stderr, "[loom_run] vision companion invalid: %s\n", st.message.c_str());
                return 1;
            }
            std::fprintf(stderr, "[loom_run] verified .vloom companion: %s (vision_tower=%d, role=%s, tensors=%zu)\n",
                         vision_path.c_str(), vloom.is_vision_tower() ? 1 : 0, vloom.role().c_str(), vloom.tensor_count());
        }
    } else {
        if (Status st = ModelConfig::load_json(model_dir + "/config.json", cfg); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return 1;
        }
        st_weights = std::make_unique<SafetensorsLoader>();
        if (Status st = SafetensorsLoader::load_dir(model_dir, *st_weights); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return 1;
        }
        weights_ptr = st_weights.get();
    }
    if (cfg.dtype != DType::BF16) {
        std::fprintf(stderr, "[loom_run] M5 runner currently expects BF16 weights\n");
        return 1;
    }
    const WeightStore& weights = *weights_ptr;
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::fprintf(stderr, "[loom_run] loaded %zu tensors (%.2f GB) in %.1f ms%s\n",
                 weights.tensor_count(), static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                 load_ms, loom_weights ? " [loom]" : " [safetensors]");

    // Tokenizer: embedded TTOK payload in .loom, else <model_dir>/tokenizer.json.
    Tokenizer tokenizer;
    bool have_tokenizer = false;
    if (loom_weights && loom_weights->tokenizer().present &&
        !loom_weights->tokenizer().tokenizer_payload.empty()) {
        const auto& payload = loom_weights->tokenizer().tokenizer_payload;
        const std::string_view js(reinterpret_cast<const char*>(payload.data()), payload.size());
        if (Status st = Tokenizer::from_json(js, tokenizer); st) {
            have_tokenizer = true;
        } else {
            std::fprintf(stderr, "[loom_run] embedded tokenizer load failed: %s\n", st.message.c_str());
        }
    } else if (!std::filesystem::is_regular_file(model_dir)) {
        const std::string tok_path = model_dir + "/tokenizer.json";
        if (std::filesystem::is_regular_file(tok_path)) {
            if (Status st = Tokenizer::load_file(tok_path, tokenizer); st) {
                have_tokenizer = true;
            } else {
                std::fprintf(stderr, "[loom_run] tokenizer load failed: %s\n", st.message.c_str());
            }
        }
    }

    std::vector<int32_t> prompt_ids;
    if (prompt_text_set) {
        if (!have_tokenizer) {
            std::fprintf(stderr, "[loom_run] --prompt requires tokenizer.json in --model dir or embedded TTOK\n");
            return 1;
        }
        if (Status st = tokenizer.encode(prompt_text, prompt_ids, true); !st) {
            std::fprintf(stderr, "[loom_run] tokenize failed: %s\n", st.message.c_str());
            return 1;
        }
        if (cfg.bos_token_id >= 0 && (prompt_ids.empty() || prompt_ids[0] != cfg.bos_token_id)) {
            prompt_ids.insert(prompt_ids.begin(), cfg.bos_token_id);
        }
        std::fprintf(stderr, "[loom_run] tokenized --prompt: %zu ids\n", prompt_ids.size());
    } else {
        prompt_ids = parse_csv_ids(prompt_csv);
    }
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "[loom_run] empty prompt\n");
        return 1;
    }
    if (prompt_ids.size() + static_cast<size_t>(max_new) > max_seq) {
        std::fprintf(stderr, "[loom_run] prompt + max_new exceeds --max-seq (%u)\n", max_seq);
        return 1;
    }

    // Optional DSpark draft companion (.loom packed with draft.* META + split fc).
    std::unique_ptr<LoomContainer> draft_loom;
    DSparkConfig dcfg;
    const WeightStore* draft_weights = nullptr;
    bool use_draft = false;
    if (!draft_model_path.empty()) {
        draft_loom = std::make_unique<LoomContainer>();
        if (Status st = LoomContainer::open_and_load_file(draft_model_path, *draft_loom); !st) {
            std::fprintf(stderr, "[loom_run] draft load failed: %s\n", st.message.c_str());
            return 1;
        }
        if (loom_weights) {
            if (Status st = draft_loom->validate_companion(*loom_weights); !st) {
                std::fprintf(stderr, "[loom_run] draft companion invalid: %s\n", st.message.c_str());
                return 1;
            }
        }
        if (Status st = load_dspark_config(*draft_loom, dcfg); !st) {
            std::fprintf(stderr, "[loom_run] draft config: %s\n", st.message.c_str());
            return 1;
        }
        draft_weights = draft_loom.get();
        const bool draft_own_embed = find_weight_any(*draft_weights, "embed_tokens.weight") != nullptr;
        const bool draft_own_lm = find_weight_any(*draft_weights, "lm_head.weight") != nullptr;
        if ((!draft_own_embed || !draft_own_lm) &&
            dcfg.hidden_size != static_cast<int64_t>(cfg.hidden_size)) {
            std::fprintf(stderr, "[loom_run] draft/target mismatch: draft hidden %lld needs own embed+lm_head (target %u)\n",
                         static_cast<long long>(dcfg.hidden_size), cfg.hidden_size);
            return 1;
        }
        if (dcfg.draft_vocab_size != static_cast<int64_t>(cfg.vocab_size)) {
            std::fprintf(stderr, "[loom_run] draft/target mismatch: draft vocab %lld vs target %u (pruned-vocab remap unsupported)\n",
                         static_cast<long long>(dcfg.draft_vocab_size), cfg.vocab_size);
            return 1;
        }
        for (int32_t tid : dcfg.target_layer_ids) {
            if (tid < 0 || static_cast<uint32_t>(tid) >= cfg.num_hidden_layers) {
                std::fprintf(stderr, "[loom_run] draft target_layer_id %d out of range (%u layers)\n",
                             tid, cfg.num_hidden_layers);
                return 1;
            }
        }
        use_draft = true;
        if (sampling_requested) {
            std::fprintf(stderr, "[loom_run] --draft currently supports greedy decode only (remove --temperature/--top-k/--top-p/--min-p/--repeat-penalty)\n");
            return 2;
        }
        std::fprintf(stderr, "[loom_run] DSpark draft: arch=%s L=%lld hidden=%lld block=%lld taps=%zu markov_rank=%lld own_embed=%d own_lm_head=%d (%.2f MB)\n",
                     dcfg.arch.c_str(), static_cast<long long>(dcfg.num_layers),
                     static_cast<long long>(dcfg.hidden_size), static_cast<long long>(dcfg.block_size),
                     dcfg.target_layer_ids.size(), static_cast<long long>(dcfg.markov_rank),
                     draft_own_embed ? 1 : 0, draft_own_lm ? 1 : 0,
                     static_cast<double>(draft_loom->vram_bytes()) / (1024.0 * 1024.0));
    }
    const uint32_t spec_slack = use_draft ? static_cast<uint32_t>(dcfg.block_size + 2) : 0u;
    const uint32_t kv_seq_cap = max_seq + spec_slack;
    int64_t draft_window_eff = static_cast<int64_t>(kv_seq_cap);
    if (use_draft) {
        if (draft_window_cli == 0) {
            draft_window_eff = static_cast<int64_t>(kv_seq_cap);
        } else if (draft_window_cli > 0) {
            draft_window_eff = draft_window_cli;
        } else if (dcfg.context_window > 0) {
            draft_window_eff = dcfg.context_window;
        } else {
            draft_window_eff = 4096; // DeepSpec/DSpark drafter window protocol default
        }
        if (draft_window_eff < dcfg.block_size + 1) draft_window_eff = dcfg.block_size + 1;
        if (draft_window_eff > static_cast<int64_t>(kv_seq_cap)) draft_window_eff = static_cast<int64_t>(kv_seq_cap);
        std::fprintf(stderr, "[loom_run] DSpark drafter window: %lld context tokens%s\n",
                     static_cast<long long>(draft_window_eff),
                     draft_window_eff >= static_cast<int64_t>(kv_seq_cap) ? " (unlimited)" : "");
    }
    const uint32_t draft_kv_cap = use_draft
        ? static_cast<uint32_t>(std::min<int64_t>(kv_seq_cap, draft_window_eff + dcfg.block_size + 2))
        : 0u;
    const uint32_t pad_lm_m = use_draft ? static_cast<uint32_t>(dcfg.lm_head_pad_m) : 0u;
    int64_t draft_cap_limit = use_draft ? dcfg.block_size : 0;
    if (use_draft) {
        if (draft_cap_cli >= 0) {
            if (draft_cap_cli < 1 || static_cast<int64_t>(draft_cap_cli) > dcfg.block_size) {
                std::fprintf(stderr, "[loom_run] --draft-cap must be in [1, block_size=%lld]\n",
                             static_cast<long long>(dcfg.block_size));
                return 2;
            }
            draft_cap_limit = draft_cap_cli;
        }
        if (conf_threshold < 0.0 || conf_threshold > 1.0) {
            std::fprintf(stderr, "[loom_run] --conf-threshold must be in [0, 1]\n");
            return 2;
        }
        if (conf_threshold > 0.0 && (!dcfg.enable_confidence_head || dcfg.markov_rank <= 0)) {
            std::fprintf(stderr, "[loom_run] --conf-threshold requires an enabled confidence head + markov chain\n");
            return 2;
        }
    }

    KvCacheConfig kv_cfg;
    kv_cfg.num_layers = cfg.num_hidden_layers;
    kv_cfg.max_seq_len = kv_seq_cap;
    kv_cfg.num_kv_heads = cfg.num_key_value_heads;
    kv_cfg.head_dim = cfg.head_dim;
    if (kv_dtype_str == "int8" || kv_dtype_str == "i8") {
        kv_cfg.dtype = DType::INT8;
    } else if (kv_dtype_str == "bf16") {
        kv_cfg.dtype = cfg.dtype;
    } else {
        std::fprintf(stderr, "[loom_run] unsupported --kv-dtype '%s' (use bf16 or int8)\n", kv_dtype_str.c_str());
        return 1;
    }
    kv_cfg.max_batch_tokens = std::max<uint32_t>(16u, chunk_size);
    if (use_draft) {
        kv_cfg.max_batch_tokens = std::max<uint32_t>(
            kv_cfg.max_batch_tokens, static_cast<uint32_t>(dcfg.block_size + 1));
    }
    KvCache kv;
    if (Status st = KvCache::create(kv_cfg, kv); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return 1;
    }

    std::vector<uint16_t> h_cos, h_sin;
    build_rope_tables_bf16(kv_seq_cap, cfg.head_dim, cfg.rope_theta, h_cos, h_sin);
    const size_t cs_bytes = h_cos.size() * sizeof(uint16_t);
    const size_t logits_bytes = static_cast<size_t>(cfg.vocab_size) * sizeof(uint16_t);
    const size_t h_row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t);
    const bool use_chunked = (chunk_size >= 16u && prompt_ids.size() >= static_cast<size_t>(chunk_size));

    void *d_tok = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_logits = nullptr;
    void *d_chunk_tok = nullptr, *d_h_chunk = nullptr, *d_h_last = nullptr;
    if (!hip_ok(hipMalloc(&d_tok, sizeof(int32_t)), "d_tok") ||
        !hip_ok(hipMalloc(&d_cos, cs_bytes), "d_cos") ||
        !hip_ok(hipMalloc(&d_sin, cs_bytes), "d_sin") ||
        !hip_ok(hipMalloc(&d_logits, logits_bytes), "d_logits") ||
        !hip_ok(hipMemcpy(d_cos, h_cos.data(), cs_bytes, hipMemcpyHostToDevice), "H2D cos") ||
        !hip_ok(hipMemcpy(d_sin, h_sin.data(), cs_bytes, hipMemcpyHostToDevice), "H2D sin")) {
        return 1;
    }
    if (use_chunked) {
        if (!hip_ok(hipMalloc(&d_chunk_tok, static_cast<size_t>(chunk_size) * sizeof(int32_t)), "d_chunk_tok") ||
            !hip_ok(hipMalloc(&d_h_chunk, static_cast<size_t>(chunk_size) * h_row_bytes), "d_h_chunk") ||
            !hip_ok(hipMalloc(&d_h_last, h_row_bytes), "d_h_last")) {
            return 1;
        }
    }

    // DSpark draft state/buffers (only when --draft is supplied).
    std::vector<void*> draft_allocs;
    std::vector<void*> draft_kv_ptrs;
    const int64_t draft_B = use_draft ? dcfg.block_size : 0;
    const int64_t verify_M = use_draft ? draft_B + 1 : 0;
    std::vector<void*> tap_decode(static_cast<size_t>(use_draft ? dcfg.target_layer_ids.size() : 0), nullptr);
    std::vector<void*> tap_chunk;
    std::vector<void*> tap_verify(static_cast<size_t>(use_draft ? dcfg.target_layer_ids.size() : 0), nullptr);
    void* d_verify_tok = nullptr;
    void* d_verify_logits = nullptr;
    void* d_verify_hidden = nullptr;
    void* d_verify_hidden_pad = nullptr;
    void* d_draft_hn = nullptr;
    void* d_draft_hn_pad = nullptr;
    void* d_draft_cos = nullptr;
    void* d_draft_sin = nullptr;
    void* d_block_tok = nullptr;
    void* d_block_pos = nullptr;
    void* d_block_store_pos = nullptr;
    void* d_block_seq = nullptr;
    void* d_shift_tmp = nullptr;
    void* d_prev_id = nullptr;
    void* d_ctx_pos_1 = nullptr;
    void* d_ctx_append_1 = nullptr;
    void* d_ctx_pos_verify = nullptr;
    void* d_ctx_append_verify = nullptr;
    void* d_ctx_pos_chunk = nullptr;
    void* d_ctx_append_chunk = nullptr;
    void* d_ctx_out_1 = nullptr;
    void* d_ctx_out_verify = nullptr;
    void* d_ctx_out_chunk = nullptr;
    void* d_draft_base_logits = nullptr;
    void* d_markov_logits = nullptr;
    void* d_draft_tokens = nullptr;
    void* d_conf_raw = nullptr;
    KvCache draft_kv;
    if (use_draft) {
        auto draft_alloc = [&](size_t bytes, const char* what) -> void* {
            void* p = nullptr;
            if (!hip_ok(hipMalloc(&p, std::max<size_t>(bytes, 256u)), what)) return nullptr;
            draft_allocs.push_back(p);
            return p;
        };
        const size_t n_taps = dcfg.target_layer_ids.size();
        for (size_t t = 0; t < n_taps; ++t) {
            tap_decode[t] = draft_alloc(h_row_bytes, "tap_decode");
            tap_verify[t] = draft_alloc(static_cast<size_t>(verify_M) * h_row_bytes, "tap_verify");
            if (!tap_decode[t] || !tap_verify[t]) return 1;
        }
        if (use_chunked) {
            tap_chunk.resize(n_taps, nullptr);
            for (size_t t = 0; t < n_taps; ++t) {
                tap_chunk[t] = draft_alloc(static_cast<size_t>(chunk_size) * h_row_bytes, "tap_chunk");
                if (!tap_chunk[t]) return 1;
            }
        }
        d_verify_tok = draft_alloc(static_cast<size_t>(verify_M) * sizeof(int32_t), "d_verify_tok");
        d_verify_logits = draft_alloc(static_cast<size_t>(pad_lm_m) * cfg.vocab_size * sizeof(uint16_t), "d_verify_logits");
        d_verify_hidden = draft_alloc(static_cast<size_t>(verify_M) * h_row_bytes, "d_verify_hidden");
        d_verify_hidden_pad = draft_alloc(static_cast<size_t>(pad_lm_m) * h_row_bytes, "d_verify_hidden_pad");
        d_draft_hn = draft_alloc(static_cast<size_t>(draft_B) * static_cast<size_t>(dcfg.hidden_size) * sizeof(uint16_t), "d_draft_hn");
        d_draft_hn_pad = draft_alloc(static_cast<size_t>(pad_lm_m) * static_cast<size_t>(dcfg.hidden_size) * sizeof(uint16_t), "d_draft_hn_pad");
        const size_t dcs_bytes = static_cast<size_t>(kv_seq_cap) * (dcfg.head_dim / 2) * sizeof(uint16_t);
        d_draft_cos = draft_alloc(dcs_bytes, "d_draft_cos");
        d_draft_sin = draft_alloc(dcs_bytes, "d_draft_sin");
        d_block_tok = draft_alloc(static_cast<size_t>(draft_B) * sizeof(int32_t), "d_block_tok");
        d_block_pos = draft_alloc(static_cast<size_t>(draft_B) * sizeof(int32_t), "d_block_pos");
        d_block_store_pos = draft_alloc(static_cast<size_t>(draft_B) * sizeof(int32_t), "d_block_store_pos");
        d_block_seq = draft_alloc(sizeof(int32_t), "d_block_seq");
        d_prev_id = draft_alloc(sizeof(int32_t), "d_prev_id");
        d_ctx_pos_1 = draft_alloc(sizeof(int32_t), "d_ctx_pos_1");
        d_ctx_append_1 = draft_alloc(sizeof(int32_t), "d_ctx_append_1");
        d_ctx_pos_verify = draft_alloc(static_cast<size_t>(verify_M) * sizeof(int32_t), "d_ctx_pos_verify");
        d_ctx_append_verify = draft_alloc(static_cast<size_t>(verify_M) * sizeof(int32_t), "d_ctx_append_verify");
        d_ctx_out_1 = draft_alloc(static_cast<size_t>(dcfg.hidden_size) * sizeof(uint16_t), "d_ctx_out_1");
        d_ctx_out_verify = draft_alloc(static_cast<size_t>(verify_M) * dcfg.hidden_size * sizeof(uint16_t), "d_ctx_out_verify");
        if (use_chunked) {
            d_ctx_pos_chunk = draft_alloc(static_cast<size_t>(chunk_size) * sizeof(int32_t), "d_ctx_pos_chunk");
            d_ctx_append_chunk = draft_alloc(static_cast<size_t>(chunk_size) * sizeof(int32_t), "d_ctx_append_chunk");
            d_ctx_out_chunk = draft_alloc(static_cast<size_t>(chunk_size) * dcfg.hidden_size * sizeof(uint16_t), "d_ctx_out_chunk");
        }
        d_draft_base_logits = draft_alloc(static_cast<size_t>(pad_lm_m) * static_cast<size_t>(dcfg.draft_vocab_size) * sizeof(uint16_t), "d_draft_base_logits");
        d_markov_logits = draft_alloc(static_cast<size_t>(dcfg.draft_vocab_size) * sizeof(uint16_t), "d_markov_logits");
        d_draft_tokens = draft_alloc(static_cast<size_t>(draft_B) * sizeof(int32_t), "d_draft_tokens");
        if (dcfg.enable_confidence_head && dcfg.markov_rank > 0) {
            d_conf_raw = draft_alloc(16u, "d_conf_raw");
        }
        if (draft_window_eff < static_cast<int64_t>(kv_seq_cap)) {
            const size_t kv_row_bytes = static_cast<size_t>(dcfg.num_kv_heads) *
                                        static_cast<size_t>(dcfg.head_dim) * sizeof(uint16_t);
            const size_t shift_rows = static_cast<size_t>(std::min<int64_t>(draft_window_eff, draft_kv_cap));
            d_shift_tmp = draft_alloc(shift_rows * kv_row_bytes, "d_shift_tmp");
        }
        if (!d_verify_tok || !d_verify_logits || !d_verify_hidden || !d_verify_hidden_pad ||
            !d_draft_hn || !d_draft_hn_pad ||
            !d_draft_cos || !d_draft_sin || !d_block_tok ||
            !d_block_store_pos ||
            !d_block_pos || !d_block_seq || !d_prev_id || !d_ctx_pos_1 || !d_ctx_append_1 ||
            !d_ctx_pos_verify || !d_ctx_append_verify || !d_ctx_out_1 || !d_ctx_out_verify ||
            !d_draft_base_logits || !d_markov_logits ||
            (use_chunked && (!d_ctx_pos_chunk || !d_ctx_append_chunk || !d_ctx_out_chunk)) ||
            (dcfg.enable_confidence_head && dcfg.markov_rank > 0 && !d_conf_raw)) {
            return 1;
        }
        std::vector<uint16_t> h_dcos, h_dsin;
        build_rope_tables_bf16(kv_seq_cap, static_cast<uint32_t>(dcfg.head_dim), dcfg.rope_theta, h_dcos, h_dsin);
        if (!hip_ok(hipMemcpy(d_draft_cos, h_dcos.data(), h_dcos.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "H2D draft cos") ||
            !hip_ok(hipMemcpy(d_draft_sin, h_dsin.data(), h_dsin.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "H2D draft sin") ||
            !hip_ok(hipMemset(d_verify_hidden_pad, 0, static_cast<size_t>(pad_lm_m) * h_row_bytes), "zero verify hidden pad") ||
            !hip_ok(hipMemset(d_draft_hn_pad, 0, static_cast<size_t>(pad_lm_m) * static_cast<size_t>(dcfg.hidden_size) * sizeof(uint16_t)), "zero draft hn pad")) {
            return 1;
        }
        KvCacheConfig dkv_cfg;
        dkv_cfg.num_layers = static_cast<uint32_t>(dcfg.num_layers);
        dkv_cfg.max_seq_len = draft_kv_cap;
        dkv_cfg.num_kv_heads = static_cast<uint32_t>(dcfg.num_kv_heads);
        dkv_cfg.head_dim = static_cast<uint32_t>(dcfg.head_dim);
        dkv_cfg.dtype = DType::BF16;
        dkv_cfg.max_batch_tokens = std::max<uint32_t>(
            16u, static_cast<uint32_t>(std::max<int64_t>(dcfg.block_size, verify_M)));
        if (Status st = KvCache::create(dkv_cfg, draft_kv); !st) {
            std::fprintf(stderr, "[loom_run] draft KV create: %s\n", st.message.c_str());
            return 1;
        }
    }

    OpsetRegistry opset;
    if (!register_core_opset_v1(opset) || !register_core_opset_v2(opset)) return 1;
    KernelRegistry kernels;
    if (Status st = register_flydsl_kernels_gfx1201(opset, kernels); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return 1;
    }
    kernels.init_modules();

    const std::vector<int32_t>* tap_layers_ptr = use_draft ? &dcfg.target_layer_ids : nullptr;
    Graph g;
    std::vector<InputBind> binds;
    if (Status st = build_decoder_graph(opset, cfg, weights, loom_weights.get(), act_group, kv, kv_seq_cap, 1u, true,
                                        d_tok, d_cos, d_sin, g, binds, tap_layers_ptr); !st) {
        std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
        return 1;
    }
    const size_t n_taps = use_draft ? dcfg.target_layer_ids.size() : 0u;

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    if (Status st = Executable::compile(g, opset, kernels, opts, exec); !st) {
        std::fprintf(stderr, "[loom_run] compile failed: %s\n", st.message.c_str());
        return 1;
    }
    std::fprintf(stderr, "[loom_run] decode graph: nodes=%zu arena=%.2f MB ws=%.2f MB kv=%.2f MB hip_graph=%d\n",
                 exec.node_count(),
                 static_cast<double>(exec.arena_bytes()) / (1024.0 * 1024.0),
                 static_cast<double>(exec.workspace_bytes()) / (1024.0 * 1024.0),
                 static_cast<double>(kv.memory_bytes()) / (1024.0 * 1024.0),
                 exec.hip_graph_eligible() ? 1 : 0);

    Bindings b(exec);
    for (const InputBind& ib : binds) {
        if (Status st = b.set_input(ib.idx, ib.ptr); !st) return 1;
    }
    if (Status st = b.set_output(0, d_logits); !st) return 1;
    if (use_draft) {
        for (size_t t = 0; t < n_taps; ++t) {
            if (Status st = b.set_output(static_cast<uint32_t>(1 + t), tap_decode[t]); !st) return 1;
        }
    }

    hipStream_t stream = nullptr;
    if (!hip_ok(hipStreamCreate(&stream), "hipStreamCreate")) return 1;
    if (Status st = exec.capture(b, stream); !st) {
        std::fprintf(stderr, "[loom_run] capture failed: %s\n", st.message.c_str());
        return 1;
    }

    Executable pf_exec, lm_exec;
    std::unique_ptr<Bindings> pf_b, lm_b;
    if (use_chunked) {
        Graph pg, lg;
        std::vector<InputBind> pbinds, lbinds;
        if (Status st = build_decoder_graph(opset, cfg, weights, loom_weights.get(), act_group, kv, kv_seq_cap, chunk_size, false,
                                            d_chunk_tok, d_cos, d_sin, pg, pbinds, tap_layers_ptr); !st) {
            std::fprintf(stderr, "[loom_run] prefill graph build: %s\n", st.message.c_str());
            return 1;
        }
        if (Status st = Executable::compile(pg, opset, kernels, opts, pf_exec); !st) {
            std::fprintf(stderr, "[loom_run] prefill compile failed: %s\n", st.message.c_str());
            return 1;
        }
        pf_b = std::make_unique<Bindings>(pf_exec);
        for (const InputBind& ib : pbinds) {
            if (Status st = pf_b->set_input(ib.idx, ib.ptr); !st) return 1;
        }
        if (Status st = pf_b->set_output(0, d_h_chunk); !st) return 1;
        if (use_draft) {
            for (size_t t = 0; t < n_taps; ++t) {
                if (Status st = pf_b->set_output(static_cast<uint32_t>(1 + t), tap_chunk[t]); !st) return 1;
            }
        }
        if (Status st = pf_exec.capture(*pf_b, stream); !st) {
            std::fprintf(stderr, "[loom_run] prefill capture failed: %s\n", st.message.c_str());
            return 1;
        }
        if (Status st = build_lm_head_graph(opset, cfg, weights, loom_weights.get(), act_group, d_h_last, lg, lbinds); !st) return 1;
        if (Status st = Executable::compile(lg, opset, kernels, opts, lm_exec); !st) return 1;
        lm_b = std::make_unique<Bindings>(lm_exec);
        for (const InputBind& ib : lbinds) {
            if (Status st = lm_b->set_input(ib.idx, ib.ptr); !st) return 1;
        }
        if (Status st = lm_b->set_output(0, d_logits); !st) return 1;
        if (Status st = lm_exec.capture(*lm_b, stream); !st) return 1;
        std::fprintf(stderr, "[loom_run] prefill graph (M=%u): nodes=%zu arena=%.2f MB ws=%.2f MB\n",
                     chunk_size, pf_exec.node_count(),
                     static_cast<double>(pf_exec.arena_bytes()) / (1024.0 * 1024.0),
                     static_cast<double>(pf_exec.workspace_bytes()) / (1024.0 * 1024.0));
    }

    // DSpark draft graphs: target verify-with-taps, draft context KV append, draft block, Markov step.
    Executable vf_lm_exec, ctx1_exec, ctx_verify_exec, ctx_chunk_exec, block_exec, draft_lm_exec;
    std::unique_ptr<Bindings> vf_lm_b, ctx1_b, ctx_verify_b, ctx_chunk_b, block_b, draft_lm_b;
    std::vector<Executable> vf_execs;
    std::vector<std::unique_ptr<Bindings>> vf_bs;
    std::vector<Executable> markov_execs;
    std::vector<std::unique_ptr<Bindings>> markov_bs;
    Executable markov_chain_exec;
    std::unique_ptr<Bindings> markov_chain_b;
    bool use_fast_markov = false;
    int64_t fast_markov_steps = 0;
    if (use_draft) {
        auto compile_capture = [&](Graph& gr, const std::vector<InputBind>& gbinds,
                                   const std::vector<void*>& outs, Executable& ex,
                                   std::unique_ptr<Bindings>& bptr) -> Status {
            if (Status st = Executable::compile(gr, opset, kernels, opts, ex); !st) return st;
            bptr = std::make_unique<Bindings>(ex);
            for (const InputBind& ib : gbinds) {
                if (Status st = bptr->set_input(ib.idx, ib.ptr); !st) return st;
            }
            for (size_t oi = 0; oi < outs.size(); ++oi) {
                if (Status st = bptr->set_output(static_cast<uint32_t>(oi), outs[oi]); !st) return st;
            }
            if (Status st = ex.capture(*bptr, stream); !st) return st;
            return Status::ok();
        };

        // Target verification graphs for every M in [1, verify_M] (confidence/cap scheduling picks M).
        // The target LM head runs once as a padded pad_lm_m-row WMMA GEMM.
        {
            vf_execs.resize(static_cast<size_t>(verify_M));
            vf_bs.resize(static_cast<size_t>(verify_M));
            for (int64_t mv = 1; mv <= verify_M; ++mv) {
                Graph vg;
                std::vector<InputBind> vbinds;
                if (Status st = build_decoder_graph(opset, cfg, weights, loom_weights.get(), act_group, kv, kv_seq_cap,
                                                    static_cast<uint32_t>(mv), false, d_verify_tok, d_cos, d_sin,
                                                    vg, vbinds, tap_layers_ptr); !st) {
                    std::fprintf(stderr, "[loom_run] verify graph M=%lld build: %s\n",
                                 static_cast<long long>(mv), st.message.c_str());
                    return 1;
                }
                std::vector<void*> vouts;
                vouts.push_back(d_verify_hidden);
                for (size_t t = 0; t < n_taps; ++t) vouts.push_back(tap_verify[t]);
                if (Status st = compile_capture(vg, vbinds, vouts, vf_execs[static_cast<size_t>(mv - 1)],
                                                vf_bs[static_cast<size_t>(mv - 1)]); !st) {
                    std::fprintf(stderr, "[loom_run] verify graph M=%lld compile/capture: %s\n",
                                 static_cast<long long>(mv), st.message.c_str());
                    return 1;
                }
            }
            Graph vlg;
            std::vector<InputBind> vlbinds;
            if (Status st = build_lmhead_pad_graph(opset, cfg, dcfg, weights, weights, loom_weights.get(), true,
                                                   d_verify_hidden_pad, vlg, vlbinds); !st) {
                std::fprintf(stderr, "[loom_run] verify lm_head build: %s\n", st.message.c_str());
                return 1;
            }
            std::vector<void*> vlouts = {d_verify_logits};
            if (Status st = compile_capture(vlg, vlbinds, vlouts, vf_lm_exec, vf_lm_b); !st) {
                std::fprintf(stderr, "[loom_run] verify lm_head compile/capture: %s\n", st.message.c_str());
                return 1;
            }
            std::fprintf(stderr, "[loom_run] draft verify graphs (M=1..%lld): nodes(M=%lld)=%zu arena=%.2f MB ws=%.2f MB\n",
                         static_cast<long long>(verify_M), static_cast<long long>(verify_M),
                         vf_execs.back().node_count(),
                         static_cast<double>(vf_execs.back().arena_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(vf_execs.back().workspace_bytes()) / (1024.0 * 1024.0));
        }

        // Draft context KV projection + append graphs (M=1 tail, M=verify_M accepted-prefix refresh).
        {
            Graph cg;
            std::vector<InputBind> cbinds;
            if (Status st = build_draft_context_graph(opset, cfg, dcfg, *draft_weights, draft_loom.get(),
                                                      draft_kv, 1, kv_seq_cap, tap_decode,
                                                      d_ctx_pos_1, d_ctx_append_1, d_draft_cos, d_draft_sin,
                                                      cg, cbinds); !st) {
                std::fprintf(stderr, "[loom_run] draft ctx1 build: %s\n", st.message.c_str());
                return 1;
            }
            std::vector<void*> couts = {d_ctx_out_1};
            if (Status st = compile_capture(cg, cbinds, couts, ctx1_exec, ctx1_b); !st) {
                std::fprintf(stderr, "[loom_run] draft ctx1 compile/capture: %s\n", st.message.c_str());
                return 1;
            }
        }
        {
            Graph cg;
            std::vector<InputBind> cbinds;
            if (Status st = build_draft_context_graph(opset, cfg, dcfg, *draft_weights, draft_loom.get(),
                                                      draft_kv, verify_M, kv_seq_cap, tap_verify,
                                                      d_ctx_pos_verify, d_ctx_append_verify, d_draft_cos, d_draft_sin,
                                                      cg, cbinds); !st) {
                std::fprintf(stderr, "[loom_run] draft ctx_verify build: %s\n", st.message.c_str());
                return 1;
            }
            std::vector<void*> couts = {d_ctx_out_verify};
            if (Status st = compile_capture(cg, cbinds, couts, ctx_verify_exec, ctx_verify_b); !st) {
                std::fprintf(stderr, "[loom_run] draft ctx_verify compile/capture: %s\n", st.message.c_str());
                return 1;
            }
        }
        if (use_chunked) {
            Graph cg;
            std::vector<InputBind> cbinds;
            if (Status st = build_draft_context_graph(opset, cfg, dcfg, *draft_weights, draft_loom.get(),
                                                      draft_kv, chunk_size, kv_seq_cap, tap_chunk,
                                                      d_ctx_pos_chunk, d_ctx_append_chunk, d_draft_cos, d_draft_sin,
                                                      cg, cbinds); !st) {
                std::fprintf(stderr, "[loom_run] draft ctx_chunk build: %s\n", st.message.c_str());
                return 1;
            }
            std::vector<void*> couts = {d_ctx_out_chunk};
            if (Status st = compile_capture(cg, cbinds, couts, ctx_chunk_exec, ctx_chunk_b); !st) {
                std::fprintf(stderr, "[loom_run] draft ctx_chunk compile/capture: %s\n", st.message.c_str());
                return 1;
            }
        }

        // Draft block forward graph (block_size queries; block K/V appended into draft cache scratch rows).
        {
            Graph bg;
            std::vector<InputBind> bbinds;
            if (Status st = build_draft_block_graph(opset, cfg, dcfg, *draft_weights, draft_loom.get(),
                                                    weights, draft_kv, kv_seq_cap,
                                                    d_block_tok, d_block_pos, d_block_store_pos, d_block_seq,
                                                    d_draft_cos, d_draft_sin, bg, bbinds); !st) {
                std::fprintf(stderr, "[loom_run] draft block build: %s\n", st.message.c_str());
                return 1;
            }
            std::vector<void*> bouts = {d_draft_hn};
            if (Status st = compile_capture(bg, bbinds, bouts, block_exec, block_b); !st) {
                std::fprintf(stderr, "[loom_run] draft block compile/capture: %s\n", st.message.c_str());
                return 1;
            }
            Graph dlg;
            std::vector<InputBind> dlbinds;
            const WeightStore* draft_head_w = &weights;
            const LoomContainer* draft_head_loom = loom_weights.get();
            if (find_weight_any(*draft_weights, "lm_head.weight") != nullptr) {
                draft_head_w = draft_weights;
                draft_head_loom = draft_loom.get();
            }
            if (Status st = build_lmhead_pad_graph(opset, cfg, dcfg, weights, *draft_head_w, draft_head_loom, false,
                                                   d_draft_hn_pad, dlg, dlbinds); !st) {
                std::fprintf(stderr, "[loom_run] draft lm_head build: %s\n", st.message.c_str());
                return 1;
            }
            std::vector<void*> dlouts = {d_draft_base_logits};
            if (Status st = compile_capture(dlg, dlbinds, dlouts, draft_lm_exec, draft_lm_b); !st) {
                std::fprintf(stderr, "[loom_run] draft lm_head compile/capture: %s\n", st.message.c_str());
                return 1;
            }
            std::fprintf(stderr, "[loom_run] draft block graph (M=%lld): nodes=%zu arena=%.2f MB ws=%.2f MB\n",
                         static_cast<long long>(draft_B), block_exec.node_count(),
                         static_cast<double>(block_exec.arena_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(block_exec.workspace_bytes()) / (1024.0 * 1024.0));
        }

        // Sequential vanilla Markov head step graphs (one per block position; base row i bound separately).
        // When markov_w1 is BF16 [V,256], markov_w2 is INT8 [V,256], and conf_threshold <= 0, use the fused
        // GPU Markov chain graph (zero intermediate logits write, zero per-step D2H syncs).
        if (dcfg.markov_rank > 0) {
            std::string w2_actual;
            const WeightTensor* w1_wt = find_weight_any(*draft_weights, "markov_head.markov_w1.weight");
            const WeightTensor* w2_wt = find_weight_any(*draft_weights, "markov_head.markov_w2.weight", &w2_actual);
            const LoomQuantEntry* w2_qe = (draft_loom && w2_wt) ? draft_loom->find_quant_for_tensor(w2_actual) : nullptr;
            const WeightTensor* ws2_wt = (w2_qe && !w2_qe->scale_tensor.empty())
                                             ? find_weight_any(*draft_weights, w2_qe->scale_tensor) : nullptr;
            if (conf_threshold <= 0.0 && dcfg.markov_rank == 256 &&
                w1_wt && w1_wt->desc.dtype == DType::BF16 && w1_wt->desc.dims[1] == 256 &&
                w2_wt && w2_wt->desc.dtype == DType::INT8 && w2_wt->desc.dims[1] == 256 &&
                ws2_wt && ws2_wt->desc.dtype == DType::FP16) {
                fast_markov_steps = std::min<int64_t>(draft_B, draft_cap_limit);
                Graph mcg;
                GraphBuilder mgb(opset, "core", 2);
                std::vector<InputBind> mcbinds;
                DraftGraphIo mio{mgb, mcbinds};
                uint32_t prev_tid = 0, base_tid = 0, w1_tid = 0, w2_tid = 0, ws2_tid = 0;
                if (Status st = mio.bind_in("prev_id", TensorDesc::make_dense(DType::INT32, {1}), d_prev_id, prev_tid); !st) {
                    std::fprintf(stderr, "[loom_run] fast markov prev_id bind: %s\n", st.message.c_str()); return 1;
                }
                if (Status st = mio.bind_in("base_logits", TensorDesc::make_dense(DType::BF16, {fast_markov_steps, dcfg.draft_vocab_size}),
                                            d_draft_base_logits, base_tid); !st) {
                    std::fprintf(stderr, "[loom_run] fast markov base bind: %s\n", st.message.c_str()); return 1;
                }
                if (Status st = mio.bind_weight(*draft_weights, "markov_head.markov_w1.weight", w1_tid); !st) return 1;
                if (Status st = mio.bind_weight(*draft_weights, "markov_head.markov_w2.weight", w2_tid); !st) return 1;
                if (Status st = mio.bind_weight(*draft_weights, w2_qe->scale_tensor, ws2_tid); !st) return 1;
                std::vector<uint32_t> mouts_tid;
                if (Status st = mgb.add_node("core", "markov_i8_w8a8_chain",
                                             {prev_tid, base_tid, w1_tid, w2_tid, ws2_tid}, 1, AttrMap{}, {}, mouts_tid); !st) {
                    std::fprintf(stderr, "[loom_run] fast markov node: %s\n", st.message.c_str()); return 1;
                }
                if (Status st = mgb.mark_output(mouts_tid[0], "draft_tokens"); !st) return 1;
                if (Status st = mgb.finalize(mcg); !st) {
                    std::fprintf(stderr, "[loom_run] fast markov finalize: %s\n", st.message.c_str()); return 1;
                }
                std::vector<void*> mcouts = {d_draft_tokens};
                if (Status st = compile_capture(mcg, mcbinds, mcouts, markov_chain_exec, markov_chain_b); !st) {
                    std::fprintf(stderr, "[loom_run] fast markov compile/capture: %s\n", st.message.c_str()); return 1;
                }
                use_fast_markov = true;
                std::fprintf(stderr, "[loom_run] fast GPU markov chain: steps=%lld V=%lld hip_graph=%d ws=%.1f KB\n",
                             static_cast<long long>(fast_markov_steps), static_cast<long long>(dcfg.draft_vocab_size),
                             markov_chain_exec.hip_graph_eligible() ? 1 : 0,
                             static_cast<double>(markov_chain_exec.workspace_bytes()) / 1024.0);
            } else {
                const size_t B = static_cast<size_t>(draft_B);
                markov_execs.resize(B);
                markov_bs.resize(B);
                const size_t row_bytes_logits = static_cast<size_t>(dcfg.draft_vocab_size) * sizeof(uint16_t);
                for (size_t i = 0; i < B; ++i) {
                    Graph mg;
                    std::vector<InputBind> mbinds;
                    void* base_row_ptr = static_cast<uint8_t*>(d_draft_base_logits) + i * row_bytes_logits;
                    void* hidden_row_ptr = static_cast<uint8_t*>(d_draft_hn_pad) +
                                           i * static_cast<size_t>(dcfg.hidden_size) * sizeof(uint16_t);
                    if (Status st = build_draft_markov_step_graph(opset, dcfg, *draft_weights, draft_loom.get(),
                                                                  base_row_ptr, d_prev_id, hidden_row_ptr,
                                                                  dcfg.enable_confidence_head, mg, mbinds); !st) {
                        std::fprintf(stderr, "[loom_run] draft markov step %zu build: %s\n", i, st.message.c_str());
                        return 1;
                    }
                    std::vector<void*> mouts = {d_markov_logits};
                    if (dcfg.enable_confidence_head) mouts.push_back(d_conf_raw);
                    if (Status st = compile_capture(mg, mbinds, mouts, markov_execs[i], markov_bs[i]); !st) {
                        std::fprintf(stderr, "[loom_run] draft markov step %zu compile/capture: %s\n", i, st.message.c_str());
                        return 1;
                    }
                }
            }
        }
    }

    std::vector<uint16_t> h_logits(cfg.vocab_size);
    auto step_token = [&](int32_t tok, int32_t pos, bool fetch_logits) -> bool {
        if (!hip_ok(hipMemcpyAsync(d_tok, &tok, sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D tok")) return false;
        if (Status st = kv.prepare_step(pos, 1, 1, stream); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return false;
        }
        if (Status st = exec.run(b, stream); !st) {
            std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
            return false;
        }
        if (fetch_logits) {
            if (!hip_ok(hipMemcpyAsync(h_logits.data(), d_logits, logits_bytes, hipMemcpyDeviceToHost, stream), "D2H logits")) return false;
            if (!hip_ok(hipStreamSynchronize(stream), "sync logits")) return false;
        }
        return true;
    };

    auto argmax_logits = [&]() -> int32_t {
        int32_t best = 0;
        float best_v = -1e38f;
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            const float v = bf16_to_f32(h_logits[i]);
            if (v > best_v) {
                best_v = v;
                best = static_cast<int32_t>(i);
            }
        }
        return best;
    };

    // Chunked prefill for full chunks of `chunk_size`, M=1 decode graph for remaining tail tokens.
    const auto t_pf0 = std::chrono::steady_clock::now();
    size_t pf_pos = 0;
    int64_t draft_ctx_len = 0; // occupied context rows in draft cache (0..draft_window_eff)
    const int64_t draft_kv_row_bytes =
        static_cast<int64_t>(dcfg.num_kv_heads) * dcfg.head_dim * 2;
    auto shift_draft_cache = [&](int64_t drop) -> bool {
        if (drop <= 0) return true;
        if (drop >= draft_ctx_len) return true;
        if (!d_shift_tmp) {
            std::fprintf(stderr, "[loom_run] draft window shift requested without scratch buffer\n");
            return false;
        }
        const size_t bytes = static_cast<size_t>(draft_ctx_len - drop) * static_cast<size_t>(draft_kv_row_bytes);
        for (int64_t l = 0; l < dcfg.num_layers; ++l) {
            void* bases[2] = {draft_kv.layer_k(static_cast<uint32_t>(l)), draft_kv.layer_v(static_cast<uint32_t>(l))};
            for (void* base : bases) {
                uint8_t* p = static_cast<uint8_t*>(base);
                if (!hip_ok(hipMemcpyAsync(d_shift_tmp, p + static_cast<size_t>(drop) * draft_kv_row_bytes,
                                           bytes, hipMemcpyDeviceToDevice, stream), "D2D draft window shift out")) return false;
                if (!hip_ok(hipMemcpyAsync(p, d_shift_tmp, bytes, hipMemcpyDeviceToDevice, stream), "D2D draft window shift in")) return false;
            }
        }
        return true;
    };
    auto compute_ctx_update = [&](int64_t abs_start, int64_t n, int64_t& drop_out, int64_t& new_len_out,
                                  std::vector<int32_t>& rope_pos, std::vector<int32_t>& slots) {
        const int64_t cur = draft_ctx_len;
        int64_t drop = std::max<int64_t>(0, cur + n - draft_window_eff);
        if (drop > cur) drop = cur;
        const int64_t kept = cur - drop;
        const int64_t capacity = draft_window_eff - kept;
        const int64_t skip = (n > capacity) ? (n - capacity) : 0;
        drop_out = drop;
        new_len_out = kept + (n - skip);
        rope_pos.assign(static_cast<size_t>(n), 0);
        slots.assign(static_cast<size_t>(n), -1);
        for (int64_t r = 0; r < n; ++r) {
            rope_pos[static_cast<size_t>(r)] = static_cast<int32_t>(abs_start + r);
            slots[static_cast<size_t>(r)] =
                (r < skip) ? -1 : static_cast<int32_t>(kept + (r - skip));
        }
    };
    int64_t prompt_tail_start = 0;
    if (use_draft) {
        prompt_tail_start = std::max<int64_t>(0, static_cast<int64_t>(prompt_ids.size()) - draft_window_eff);
    } else {
        prompt_tail_start = 0;
    }
    std::vector<int32_t> ctx_prompt_pos(prompt_ids.size());
    std::vector<int32_t> ctx_prompt_slot(prompt_ids.size(), -1);
    if (use_draft) {
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            ctx_prompt_pos[i] = static_cast<int32_t>(i);
            ctx_prompt_slot[i] = (static_cast<int64_t>(i) >= prompt_tail_start)
                                     ? static_cast<int32_t>(static_cast<int64_t>(i) - prompt_tail_start)
                                     : -1;
        }
    }
    bool prefix_cache_hit = false;
    int64_t prefix_hit_len = 0;
    std::vector<int32_t> planned_pos, planned_slots;
    if (!prefix_cache_path.empty()) {
        int64_t loaded_draft_ctx = 0;
        prefix_cache_hit = prefix_cache_load(prefix_cache_path, kv, cfg,
                                             use_draft ? &draft_kv : nullptr,
                                             use_draft ? &dcfg : nullptr,
                                             draft_window_eff, prompt_ids, h_logits,
                                             prefix_hit_len, loaded_draft_ctx);
        if (prefix_cache_hit) {
            pf_pos = static_cast<size_t>(prefix_hit_len);
            if (use_draft) draft_ctx_len = loaded_draft_ctx;
            std::fprintf(stderr, "[loom_run] prefix cache HIT: %lld tokens%s\n",
                         static_cast<long long>(prefix_hit_len),
                         prefix_hit_len == static_cast<int64_t>(prompt_ids.size()) ? " (full prompt)" : "");
        } else {
            std::fprintf(stderr, "[loom_run] prefix cache miss: %s\n", prefix_cache_path.c_str());
        }
    }
    if (use_chunked) {
        while (pf_pos + static_cast<size_t>(chunk_size) <= prompt_ids.size()) {
            const size_t cbytes = static_cast<size_t>(chunk_size) * sizeof(int32_t);
            if (!hip_ok(hipMemcpyAsync(d_chunk_tok, prompt_ids.data() + pf_pos, cbytes, hipMemcpyHostToDevice, stream), "H2D chunk_tok")) return 1;
            if (Status st = kv.prepare_step(static_cast<int32_t>(pf_pos), static_cast<int32_t>(chunk_size), static_cast<int32_t>(chunk_size), stream); !st) {
                std::fprintf(stderr, "[loom_run] %s\n", st.message.c_str());
                return 1;
            }
            if (Status st = pf_exec.run(*pf_b, stream); !st) {
                std::fprintf(stderr, "[loom_run] prefill run failed: %s\n", st.message.c_str());
                return 1;
            }
            if (use_draft) {
                if (!prefix_cache_hit) {
                    if (static_cast<int64_t>(pf_pos + chunk_size) > prompt_tail_start) {
                        if (!hip_ok(hipMemcpyAsync(d_ctx_pos_chunk, ctx_prompt_pos.data() + pf_pos, cbytes,
                                                   hipMemcpyHostToDevice, stream), "H2D ctx_chunk pos") ||
                            !hip_ok(hipMemcpyAsync(d_ctx_append_chunk, ctx_prompt_slot.data() + pf_pos, cbytes,
                                                   hipMemcpyHostToDevice, stream), "H2D ctx_chunk append")) return 1;
                        if (Status st = ctx_chunk_exec.run(*ctx_chunk_b, stream); !st) {
                            std::fprintf(stderr, "[loom_run] draft ctx_chunk run failed: %s\n", st.message.c_str());
                            return 1;
                        }
                    }
                } else {
                    int64_t drop = 0, new_len = 0;
                    compute_ctx_update(static_cast<int64_t>(pf_pos), static_cast<int64_t>(chunk_size),
                                       drop, new_len, planned_pos, planned_slots);
                    if (drop > 0 && !shift_draft_cache(drop)) return 1;
                    for (uint32_t ci = 0; ci < chunk_size; ++ci) {
                        ctx_prompt_pos[pf_pos + ci] = planned_pos[ci];
                        ctx_prompt_slot[pf_pos + ci] = planned_slots[ci];
                    }
                    if (!hip_ok(hipMemcpyAsync(d_ctx_pos_chunk, ctx_prompt_pos.data() + pf_pos, cbytes,
                                               hipMemcpyHostToDevice, stream), "H2D ctx_chunk pos") ||
                        !hip_ok(hipMemcpyAsync(d_ctx_append_chunk, ctx_prompt_slot.data() + pf_pos, cbytes,
                                               hipMemcpyHostToDevice, stream), "H2D ctx_chunk append")) return 1;
                    if (Status st = ctx_chunk_exec.run(*ctx_chunk_b, stream); !st) {
                        std::fprintf(stderr, "[loom_run] draft ctx_chunk run failed: %s\n", st.message.c_str());
                        return 1;
                    }
                    draft_ctx_len = new_len;
                }
            }
            pf_pos += static_cast<size_t>(chunk_size);
        }
        if (pf_pos == prompt_ids.size() &&
            !(prefix_cache_hit && prefix_hit_len == static_cast<int64_t>(prompt_ids.size()))) {
            uint8_t* last_row = static_cast<uint8_t*>(d_h_chunk) + static_cast<size_t>(chunk_size - 1u) * h_row_bytes;
            if (!hip_ok(hipMemcpyAsync(d_h_last, last_row, h_row_bytes, hipMemcpyDeviceToDevice, stream), "D2D h_last")) return 1;
            if (Status st = lm_exec.run(*lm_b, stream); !st) return 1;
            if (!hip_ok(hipMemcpyAsync(h_logits.data(), d_logits, logits_bytes, hipMemcpyDeviceToHost, stream), "D2H logits")) return 1;
            if (!hip_ok(hipStreamSynchronize(stream), "sync logits")) return 1;
        }
    }
    for (size_t i = pf_pos; i < prompt_ids.size(); ++i) {
        const bool last = (i + 1 == prompt_ids.size());
        if (!step_token(prompt_ids[i], static_cast<int32_t>(i), last)) return 1;
        if (!use_draft) {
            // no draft context to refresh
        } else if (!prefix_cache_hit) {
            if (ctx_prompt_slot[i] >= 0) {
                if (!hip_ok(hipMemcpyAsync(d_ctx_pos_1, &ctx_prompt_pos[i], sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D ctx1 pos") ||
                    !hip_ok(hipMemcpyAsync(d_ctx_append_1, &ctx_prompt_slot[i], sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D ctx1 append")) return 1;
                if (Status st = ctx1_exec.run(*ctx1_b, stream); !st) {
                    std::fprintf(stderr, "[loom_run] draft ctx1 run failed: %s\n", st.message.c_str());
                    return 1;
                }
            }
        } else {
            int64_t drop = 0, new_len = 0;
            compute_ctx_update(static_cast<int64_t>(i), 1, drop, new_len, planned_pos, planned_slots);
            if (drop > 0 && !shift_draft_cache(drop)) return 1;
            ctx_prompt_pos[i] = planned_pos[0];
            ctx_prompt_slot[i] = planned_slots[0];
            if (!hip_ok(hipMemcpyAsync(d_ctx_pos_1, &ctx_prompt_pos[i], sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D ctx1 pos") ||
                !hip_ok(hipMemcpyAsync(d_ctx_append_1, &ctx_prompt_slot[i], sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D ctx1 append")) return 1;
            if (Status st = ctx1_exec.run(*ctx1_b, stream); !st) {
                std::fprintf(stderr, "[loom_run] draft ctx1 run failed: %s\n", st.message.c_str());
                return 1;
            }
            draft_ctx_len = new_len;
        }
    }
    if (use_draft && !prefix_cache_hit) {
        draft_ctx_len = std::min<int64_t>(static_cast<int64_t>(prompt_ids.size()), draft_window_eff);
    }
    const auto t_pf1 = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
    if (!prefix_cache_path.empty()) {
        if (prefix_cache_save(prefix_cache_path, kv, cfg,
                              use_draft ? &draft_kv : nullptr,
                              use_draft ? &dcfg : nullptr,
                              static_cast<uint32_t>(draft_ctx_len),
                              prompt_ids, h_logits)) {
            std::fprintf(stderr, "[loom_run] prefix cache saved: %s (%zu tokens, draft_ctx=%lld)\n",
                         prefix_cache_path.c_str(), prompt_ids.size(), static_cast<long long>(draft_ctx_len));
        } else {
            std::fprintf(stderr, "[loom_run] prefix cache save failed: %s\n", prefix_cache_path.c_str());
        }
    }

    if (!dump_logits_path.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(logits_bytes));
    }

    // Decode loop: sampler-driven (temperature/top-k/top-p/min-p/repetition
    // penalty; greedy when temperature <= 0) for the non-draft path, greedy
    // argmax for the DSpark speculative path.
    std::vector<int32_t> generated;
    std::vector<int32_t> penalty_history = prompt_ids;
    auto sample_from_logits = [&](SampleResult& sr) -> bool {
        if (Status st = sampler.sample_bf16(h_logits.data(), cfg.vocab_size,
                                            penalty_history.data(), penalty_history.size(), sr); !st) {
            std::fprintf(stderr, "[loom_run] sample failed: %s\n", st.message.c_str());
            return false;
        }
        return true;
    };
    int32_t next_tok = 0;
    if (!use_draft) {
        SampleResult first_sample;
        if (!sample_from_logits(first_sample)) return 1;
        next_tok = first_sample.token;
    } else {
        next_tok = argmax_logits();
    }
    generated.push_back(next_tok);
    penalty_history.push_back(next_tok);
    int32_t pos = static_cast<int32_t>(prompt_ids.size());
    int spec_rounds = 0;
    int spec_accepted = 0;
    int spec_proposed = 0;
    double spec_draft_ms = 0.0, spec_markov_ms = 0.0, spec_verify_ms = 0.0, spec_ctx_ms = 0.0;

    const auto t_dc0 = std::chrono::steady_clock::now();
    if (!use_draft) {
        for (int step = 1; step < max_new; ++step) {
            if (!ignore_eos && is_eos(next_tok, cfg.eos_token_ids)) break;
            if (!step_token(next_tok, pos++, true)) return 1;
            SampleResult sr;
            if (!sample_from_logits(sr)) return 1;
            next_tok = sr.token;
            generated.push_back(next_tok);
            penalty_history.push_back(next_tok);
        }
    } else {
        const int64_t B = draft_B;
        const int64_t V = dcfg.draft_vocab_size;
        std::vector<uint16_t> h_verify_logits(static_cast<size_t>(verify_M) * static_cast<size_t>(V));
        std::vector<uint16_t> h_step_logits(static_cast<size_t>(V));
        std::vector<uint16_t> h_conf_buf(1, 0);
        std::vector<uint16_t> h_base_logits;
        if (dcfg.markov_rank <= 0) h_base_logits.resize(static_cast<size_t>(B) * static_cast<size_t>(V));
        std::vector<int32_t> draft_tokens(static_cast<size_t>(B), 0);
        std::vector<int32_t> host_block_tok(static_cast<size_t>(B));
        std::vector<int32_t> host_block_pos(static_cast<size_t>(B));
        std::vector<int32_t> host_block_store(static_cast<size_t>(B));
        std::vector<int32_t> host_verify_tokens(static_cast<size_t>(verify_M));
        std::vector<int32_t> host_verify_pos(static_cast<size_t>(verify_M));
        std::vector<int32_t> host_ctx_pos(static_cast<size_t>(verify_M));
        std::vector<int32_t> host_ctx_append(static_cast<size_t>(verify_M));
        std::vector<int32_t> planned_pos, planned_slots;
        auto argmax_row = [](const uint16_t* row, int64_t n) -> int32_t {
            int32_t best = 0;
            float best_v = -1e38f;
            for (int64_t i = 0; i < n; ++i) {
                const float v = bf16_to_f32(row[i]);
                if (v > best_v) { best_v = v; best = static_cast<int32_t>(i); }
            }
            return best;
        };
        int32_t anchor_tok = next_tok;
        int32_t p = pos;
        while (static_cast<int>(generated.size()) < max_new) {
            if (!ignore_eos && is_eos(generated.back(), cfg.eos_token_ids)) break;
            if (static_cast<int64_t>(p) + verify_M + 1 > static_cast<int64_t>(kv_seq_cap)) break;

            host_block_tok[0] = anchor_tok;
            for (int64_t i = 1; i < B; ++i) host_block_tok[static_cast<size_t>(i)] = static_cast<int32_t>(dcfg.mask_token_id);
            for (int64_t i = 0; i < B; ++i) host_block_pos[static_cast<size_t>(i)] = p + static_cast<int32_t>(i);
            for (int64_t i = 0; i < B; ++i) host_block_store[static_cast<size_t>(i)] = static_cast<int32_t>(draft_ctx_len + i);
            if (!hip_ok(hipMemcpyAsync(d_block_tok, host_block_tok.data(), host_block_tok.size() * sizeof(int32_t),
                                       hipMemcpyHostToDevice, stream), "H2D block_tok") ||
                !hip_ok(hipMemcpyAsync(d_block_pos, host_block_pos.data(), host_block_pos.size() * sizeof(int32_t),
                                       hipMemcpyHostToDevice, stream), "H2D block_pos") ||
                !hip_ok(hipMemcpyAsync(d_block_store_pos, host_block_store.data(), host_block_store.size() * sizeof(int32_t),
                                       hipMemcpyHostToDevice, stream), "H2D block_store_pos")) return 1;
            const int32_t block_seq = static_cast<int32_t>(draft_ctx_len) + static_cast<int32_t>(B);
            if (!hip_ok(hipMemcpyAsync(d_block_seq, &block_seq, sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D block_seq")) return 1;
            const auto t_dr0 = std::chrono::steady_clock::now();
            if (Status st = block_exec.run(*block_b, stream); !st) {
                std::fprintf(stderr, "[loom_run] draft block run failed: %s\n", st.message.c_str());
                return 1;
            }
            if (!hip_ok(hipMemcpyAsync(d_draft_hn_pad, d_draft_hn,
                                       static_cast<size_t>(draft_B) * static_cast<size_t>(dcfg.hidden_size) * sizeof(uint16_t),
                                       hipMemcpyDeviceToDevice, stream), "D2D draft hn pad")) return 1;
            if (Status st = draft_lm_exec.run(*draft_lm_b, stream); !st) {
                std::fprintf(stderr, "[loom_run] draft lm_head run failed: %s\n", st.message.c_str());
                return 1;
            }
            const auto t_dr1 = std::chrono::steady_clock::now();
            spec_draft_ms += std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();

            int64_t proposed_count = 0;
            if (dcfg.markov_rank > 0) {
                if (use_fast_markov) {
                    if (!hip_ok(hipMemcpyAsync(d_prev_id, &anchor_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D prev_id")) return 1;
                    if (Status st = markov_chain_exec.run(*markov_chain_b, stream); !st) {
                        std::fprintf(stderr, "[loom_run] draft markov chain run failed: %s\n", st.message.c_str());
                        return 1;
                    }
                    if (!hip_ok(hipMemcpyAsync(draft_tokens.data(), d_draft_tokens,
                                               static_cast<size_t>(fast_markov_steps) * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, stream), "D2H draft_tokens") ||
                        !hip_ok(hipStreamSynchronize(stream), "sync markov")) return 1;
                    proposed_count = fast_markov_steps;
                } else {
                    for (int64_t i = 0; i < B && i < draft_cap_limit; ++i) {
                        const int32_t prev = (i == 0) ? anchor_tok : draft_tokens[static_cast<size_t>(i - 1)];
                        if (!hip_ok(hipMemcpyAsync(d_prev_id, &prev, sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D prev_id")) return 1;
                        if (Status st = markov_execs[static_cast<size_t>(i)].run(*markov_bs[static_cast<size_t>(i)], stream); !st) {
                            std::fprintf(stderr, "[loom_run] draft markov run failed: %s\n", st.message.c_str());
                            return 1;
                        }
                        if (!hip_ok(hipMemcpyAsync(h_step_logits.data(), d_markov_logits,
                                                   static_cast<size_t>(V) * sizeof(uint16_t), hipMemcpyDeviceToHost, stream), "D2H markov")) return 1;
                        if (dcfg.enable_confidence_head && d_conf_raw) {
                            if (!hip_ok(hipMemcpyAsync(h_conf_buf.data(), d_conf_raw, sizeof(uint16_t),
                                                       hipMemcpyDeviceToHost, stream), "D2H confidence")) return 1;
                        }
                        if (!hip_ok(hipStreamSynchronize(stream), "sync markov")) return 1;
                        if (dcfg.enable_confidence_head && d_conf_raw && conf_threshold > 0.0) {
                            const float raw_conf = bf16_to_f32(h_conf_buf[0]);
                            const float conf = 1.0f / (1.0f + std::exp(-raw_conf));
                            if (conf < conf_threshold) break;
                        }
                        draft_tokens[static_cast<size_t>(i)] = argmax_row(h_step_logits.data(), V);
                        proposed_count = i + 1;
                    }
                }
            } else {
                if (!hip_ok(hipMemcpyAsync(h_base_logits.data(), d_draft_base_logits,
                                           static_cast<size_t>(B) * static_cast<size_t>(V) * sizeof(uint16_t),
                                           hipMemcpyDeviceToHost, stream), "D2H base logits") ||
                    !hip_ok(hipStreamSynchronize(stream), "sync base logits")) return 1;
                proposed_count = std::min<int64_t>(B, draft_cap_limit);
                for (int64_t i = 0; i < proposed_count; ++i) {
                    draft_tokens[static_cast<size_t>(i)] =
                        argmax_row(h_base_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(V), V);
                }
            }
            spec_rounds += 1;
            spec_proposed += static_cast<int>(proposed_count);
            const auto t_mk1 = std::chrono::steady_clock::now();
            spec_markov_ms += std::chrono::duration<double, std::milli>(t_mk1 - t_dr1).count();

            // Target verification of [anchor, draft...] with M = proposed_count + 1.
            const int64_t verify_n = proposed_count + 1;
            host_verify_tokens[0] = anchor_tok;
            for (int64_t i = 0; i < proposed_count; ++i) {
                host_verify_tokens[static_cast<size_t>(i + 1)] = draft_tokens[static_cast<size_t>(i)];
            }
            for (int64_t i = 0; i < verify_n; ++i) host_verify_pos[static_cast<size_t>(i)] = p + static_cast<int32_t>(i);
            if (!hip_ok(hipMemcpyAsync(d_verify_tok, host_verify_tokens.data(),
                                       static_cast<size_t>(verify_n) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                        "H2D verify_tok")) return 1;
            if (Status st = kv.prepare_explicit(host_verify_pos.data(), static_cast<int32_t>(verify_n),
                                                p + static_cast<int32_t>(verify_n), stream); !st) {
                std::fprintf(stderr, "[loom_run] verify prepare_explicit failed: %s\n", st.message.c_str());
                return 1;
            }
            if (Status st = vf_execs[static_cast<size_t>(proposed_count)].run(
                    *vf_bs[static_cast<size_t>(proposed_count)], stream); !st) {
                std::fprintf(stderr, "[loom_run] verify graph M=%lld run failed: %s\n",
                             static_cast<long long>(verify_n), st.message.c_str());
                return 1;
            }
            if (!hip_ok(hipMemcpyAsync(d_verify_hidden_pad, d_verify_hidden,
                                       static_cast<size_t>(verify_n) * h_row_bytes,
                                       hipMemcpyDeviceToDevice, stream), "D2D verify hidden pad")) return 1;
            if (Status st = vf_lm_exec.run(*vf_lm_b, stream); !st) {
                std::fprintf(stderr, "[loom_run] verify lm_head run failed: %s\n", st.message.c_str());
                return 1;
            }
            if (!hip_ok(hipMemcpyAsync(h_verify_logits.data(), d_verify_logits,
                                       static_cast<size_t>(verify_n) * static_cast<size_t>(V) * sizeof(uint16_t),
                                       hipMemcpyDeviceToHost, stream), "D2H verify logits") ||
                !hip_ok(hipStreamSynchronize(stream), "sync verify logits")) return 1;

            int64_t m = 0;
            while (m < proposed_count) {
                const int32_t tgt = argmax_row(h_verify_logits.data() +
                                               static_cast<size_t>(m) * static_cast<size_t>(V), V);
                if (tgt != draft_tokens[static_cast<size_t>(m)]) break;
                ++m;
            }
            const int32_t bonus = argmax_row(h_verify_logits.data() +
                                             static_cast<size_t>(m) * static_cast<size_t>(V), V);
            spec_accepted += static_cast<int>(m);
            const auto t_vf1 = std::chrono::steady_clock::now();
            spec_verify_ms += std::chrono::duration<double, std::milli>(t_vf1 - t_mk1).count();

            // Refresh draft context KV for committed rows positions p..p+m (rollback rejected suffix),
            // sliding the drafter context window when it overflows.
            const int64_t accepted_rows = m + 1;
            int64_t ctx_drop = 0, ctx_new_len = 0;
            compute_ctx_update(p, accepted_rows, ctx_drop, ctx_new_len, planned_pos, planned_slots);
            if (ctx_drop > 0 && !shift_draft_cache(ctx_drop)) return 1;
            for (int64_t i = 0; i < verify_M; ++i) {
                if (i < accepted_rows) {
                    host_ctx_pos[static_cast<size_t>(i)] = planned_pos[static_cast<size_t>(i)];
                    host_ctx_append[static_cast<size_t>(i)] = planned_slots[static_cast<size_t>(i)];
                } else {
                    host_ctx_pos[static_cast<size_t>(i)] = 0;
                    host_ctx_append[static_cast<size_t>(i)] = -1;
                }
            }
            if (!hip_ok(hipMemcpyAsync(d_ctx_pos_verify, host_ctx_pos.data(),
                                       host_ctx_pos.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D ctx_verify pos") ||
                !hip_ok(hipMemcpyAsync(d_ctx_append_verify, host_ctx_append.data(),
                                       host_ctx_append.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D ctx_verify append")) return 1;
            if (Status st = ctx_verify_exec.run(*ctx_verify_b, stream); !st) {
                std::fprintf(stderr, "[loom_run] draft ctx_verify run failed: %s\n", st.message.c_str());
                return 1;
            }
            draft_ctx_len = ctx_new_len;
            const auto t_ctx1 = std::chrono::steady_clock::now();
            spec_ctx_ms += std::chrono::duration<double, std::milli>(t_ctx1 - t_vf1).count();

            bool stop = false;
            for (int64_t i = 0; i < m && static_cast<int>(generated.size()) < max_new; ++i) {
                const int32_t t = draft_tokens[static_cast<size_t>(i)];
                generated.push_back(t);
                if (!ignore_eos && is_eos(t, cfg.eos_token_ids)) { stop = true; break; }
            }
            if (!stop && static_cast<int>(generated.size()) < max_new) {
                generated.push_back(bonus);
                if (!ignore_eos && is_eos(bonus, cfg.eos_token_ids)) stop = true;
            }
            p += static_cast<int32_t>(m + 1);
            anchor_tok = bonus;
            if (stop) break;
        }
        next_tok = generated.back();
    }
    const auto t_dc1 = std::chrono::steady_clock::now();
    const double dc_ms = std::chrono::duration<double, std::milli>(t_dc1 - t_dc0).count();
    const int dc_n = std::max(0, static_cast<int>(generated.size()) - 1);

    std::printf("GENERATED_IDS:");
    for (size_t i = 0; i < generated.size(); ++i) {
        std::printf("%s%d", (i == 0 ? " " : ","), generated[i]);
    }
    std::printf("\n");
    if (have_tokenizer) {
        std::string gen_text;
        if (Status st = tokenizer.decode(generated, gen_text, true); st) {
            std::printf("GENERATED_TEXT:");
            std::fwrite(gen_text.data(), 1, gen_text.size(), stdout);
            std::printf("\n");
        } else {
            std::fprintf(stderr, "[loom_run] decode failed: %s\n", st.message.c_str());
        }
    }
    std::fprintf(stderr,
                 "[loom_run] prefill=%zu tok (%.1f ms, %.1f tok/s) | decode=%d tok (%.1f ms, %.2f ms/tok, %.2f tok/s) | replays=%llu/%llu\n",
                 prompt_ids.size(), pf_ms, pf_ms > 0.0 ? (prompt_ids.size() * 1000.0 / pf_ms) : 0.0,
                 dc_n, dc_ms,
                 dc_n > 0 ? dc_ms / dc_n : 0.0,
                 dc_ms > 0.0 ? (dc_n * 1000.0 / dc_ms) : 0.0,
                 static_cast<unsigned long long>(pf_exec.hip_graph_replay_count()),
                 static_cast<unsigned long long>(exec.hip_graph_replay_count()));

    if (use_draft) {
        std::fprintf(stderr,
                     "[loom_run] DSpark spec: rounds=%d proposed=%d accepted=%d (%.2f tok/round, %.1f%% acceptance)\n"
                     "[loom_run] DSpark phase avg: draft=%.2f ms markov=%.2f ms verify=%.2f ms ctx=%.2f ms per round\n",
                     spec_rounds, spec_proposed, spec_accepted,
                     spec_rounds > 0 ? static_cast<double>(spec_accepted) / spec_rounds : 0.0,
                     spec_proposed > 0 ? 100.0 * spec_accepted / spec_proposed : 0.0,
                     spec_rounds > 0 ? spec_draft_ms / spec_rounds : 0.0,
                     spec_rounds > 0 ? spec_markov_ms / spec_rounds : 0.0,
                     spec_rounds > 0 ? spec_verify_ms / spec_rounds : 0.0,
                     spec_rounds > 0 ? spec_ctx_ms / spec_rounds : 0.0);
    }

    if (do_profile) {
        auto dump_prof = [](const char* tag, const std::vector<Executable::NodeProfile>& prof) {
            double sum = 0.0;
            for (const auto& p : prof) sum += p.total_ms;
            std::fprintf(stderr, "\n[profile %s] total=%.3f ms (sum of events)\n", tag, sum);
            for (const auto& p : prof) {
                std::fprintf(stderr, "  %6.3f ms (%5.1f%%) x%3u (avg %6.2f us)  %s\n",
                             p.total_ms, sum > 0.0 ? 100.0 * p.total_ms / sum : 0.0,
                             p.count, p.count > 0 ? p.total_ms * 1000.0 / p.count : 0.0,
                             p.label.c_str());
            }
        };
        if (use_chunked) {
            std::vector<Executable::NodeProfile> pprof;
            (void)kv.prepare_step(0, static_cast<int32_t>(chunk_size), static_cast<int32_t>(chunk_size), stream);
            if (Status st = pf_exec.profile_nodes(*pf_b, stream, 5, pprof); st) dump_prof("prefill M=chunk", pprof);
        }
        std::vector<Executable::NodeProfile> dprof;
        (void)kv.prepare_step(static_cast<int32_t>(prompt_ids.size()), 1, 1, stream);
        if (Status st = exec.profile_nodes(b, stream, 10, dprof); st) dump_prof("decode M=1", dprof);
        if (use_draft) {
            std::vector<Executable::NodeProfile> bprof, vprof;
            if (Status st = block_exec.profile_nodes(*block_b, stream, 5, bprof); st) dump_prof("draft block", bprof);
            if (Status st = vf_execs.back().profile_nodes(*vf_bs.back(), stream, 5, vprof); st) dump_prof("target verify", vprof);
        }
    }

    if (d_chunk_tok) (void)hipFree(d_chunk_tok);
    if (d_h_chunk) (void)hipFree(d_h_chunk);
    if (d_h_last) (void)hipFree(d_h_last);
    (void)hipFree(d_tok);
    (void)hipFree(d_cos);
    (void)hipFree(d_sin);
    (void)hipFree(d_logits);
    for (void* p : draft_allocs) {
        if (p) (void)hipFree(p);
    }
    (void)hipStreamDestroy(stream);
    return 0;
}
