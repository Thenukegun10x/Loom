#include "loom/lfm3_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(LOOM_HAS_HIP)
#include <hip/hip_runtime.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "ole32.lib")
#endif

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

Status decode_image_rgb(
    const uint8_t* data, size_t size,
    int& out_w, int& out_h, std::vector<uint8_t>& out_rgb) {
    out_w = 0;
    out_h = 0;
    out_rgb.clear();
    if (!data || size == 0) {
        return Status::error(StatusCode::InvalidArg, "empty image payload");
    }
#if defined(_WIN32)
    HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_co_init = (hr_co == S_OK || hr_co == S_FALSE);

    IWICImagingFactory* factory = nullptr;
    HRESULT hr = CoCreateInstance(
        CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
        IID_PPV_ARGS(&factory));
    if (FAILED(hr) || !factory) {
        if (did_co_init) CoUninitialize();
        return Status::error(StatusCode::BackendError, "WIC factory init failed");
    }

    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    Status res = Status::ok();

    auto cleanup = [&]() {
        if (conv) conv->Release();
        if (frame) frame->Release();
        if (decoder) decoder->Release();
        if (stream) stream->Release();
        if (factory) factory->Release();
        if (did_co_init) CoUninitialize();
    };

    hr = factory->CreateStream(&stream);
    if (FAILED(hr)) { cleanup(); return Status::error(StatusCode::BackendError, "WIC CreateStream failed"); }
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(data), static_cast<DWORD>(size));
    if (FAILED(hr)) { cleanup(); return Status::error(StatusCode::InvalidArg, "WIC InitializeFromMemory failed"); }
    hr = factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder);
    if (FAILED(hr)) { cleanup(); return Status::error(StatusCode::InvalidArg, "unsupported or corrupt image format"); }
    hr = decoder->GetFrame(0, &frame);
    if (FAILED(hr)) { cleanup(); return Status::error(StatusCode::InvalidArg, "failed to decode image frame 0"); }

    UINT w = 0, h = 0;
    hr = frame->GetSize(&w, &h);
    if (FAILED(hr) || w == 0 || h == 0) {
        cleanup();
        return Status::error(StatusCode::InvalidArg, "invalid image dimensions");
    }

    hr = factory->CreateFormatConverter(&conv);
    if (FAILED(hr)) { cleanup(); return Status::error(StatusCode::BackendError, "WIC CreateFormatConverter failed"); }
    hr = conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) { cleanup(); return Status::error(StatusCode::InvalidArg, "WIC RGB conversion failed"); }

    const UINT stride = w * 3u;
    out_rgb.resize(static_cast<size_t>(stride) * static_cast<size_t>(h));
    hr = conv->CopyPixels(nullptr, stride, static_cast<UINT>(out_rgb.size()), out_rgb.data());
    if (FAILED(hr)) {
        out_rgb.clear();
        cleanup();
        return Status::error(StatusCode::InvalidArg, "WIC CopyPixels failed");
    }
    out_w = static_cast<int>(w);
    out_h = static_cast<int>(h);
    cleanup();
    return res;
#else
    (void)data; (void)size;
    return Status::error(StatusCode::Unsupported, "image decoding currently requires Windows WIC");
#endif
}

Status smart_resize_lfm3(
    int height, int width, int factor, int min_pixels, int max_pixels,
    int& out_h, int& out_w) {
    if (height <= 0 || width <= 0 || factor <= 0) {
        return Status::error(StatusCode::InvalidArg, "smart_resize: invalid dimensions");
    }
    const double hi = static_cast<double>(std::max(height, width));
    const double lo = static_cast<double>(std::min(height, width));
    if (hi / lo > 200.0) {
        return Status::error(StatusCode::InvalidArg, "smart_resize: aspect ratio exceeds 200");
    }
    const double f = static_cast<double>(factor);
    int64_t hb = static_cast<int64_t>(std::llround(height / f)) * factor;
    int64_t wb = static_cast<int64_t>(std::llround(width / f)) * factor;
    if (hb < factor) hb = factor;
    if (wb < factor) wb = factor;
    if (hb * wb > static_cast<int64_t>(max_pixels)) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        hb = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(height / beta / f)) * factor);
        wb = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(width / beta / f)) * factor);
    } else if (hb * wb < static_cast<int64_t>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        hb = static_cast<int64_t>(std::ceil(height * beta / f)) * factor;
        wb = static_cast<int64_t>(std::ceil(width * beta / f)) * factor;
    }
    out_h = static_cast<int>(hb);
    out_w = static_cast<int>(wb);
    return Status::ok();
}

Status preprocess_lfm3_image_bf16(
    const uint8_t* rgb, int in_w, int in_h,
    const Lfm3VisionConfig& vcfg,
    int min_pixels, int max_pixels,
    int& out_grid_h, int& out_grid_w,
    std::vector<uint16_t>& out_pixels_bf16) {
    const int P = static_cast<int>(vcfg.patch_size);
    const int M = static_cast<int>(vcfg.spatial_merge_size);
    const int T = static_cast<int>(vcfg.temporal_patch_size);
    const int C = static_cast<int>(vcfg.in_channels);
    const int factor = P * M;
    int rh = 0, rw = 0;
    if (Status st = smart_resize_lfm3(in_h, in_w, factor, min_pixels, max_pixels, rh, rw); !st) return st;

    // Bilinear resize into planar CHW float normalized to [-1, 1] (mean=0.5, std=0.5).
    std::vector<float> chw(static_cast<size_t>(C) * static_cast<size_t>(rh) * static_cast<size_t>(rw), 0.0f);
    const float sx_scale = static_cast<float>(in_w) / static_cast<float>(rw);
    const float sy_scale = static_cast<float>(in_h) / static_cast<float>(rh);
    for (int y = 0; y < rh; ++y) {
        const float fy = std::clamp((static_cast<float>(y) + 0.5f) * sy_scale - 0.5f, 0.0f, static_cast<float>(in_h - 1));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, in_h - 1);
        const float wy = fy - static_cast<float>(y0);
        for (int x = 0; x < rw; ++x) {
            const float fx = std::clamp((static_cast<float>(x) + 0.5f) * sx_scale - 0.5f, 0.0f, static_cast<float>(in_w - 1));
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = std::min(x0 + 1, in_w - 1);
            const float wx = fx - static_cast<float>(x0);
            for (int c = 0; c < C; ++c) {
                const float v00 = static_cast<float>(rgb[(static_cast<size_t>(y0) * in_w + x0) * 3u + c]);
                const float v01 = static_cast<float>(rgb[(static_cast<size_t>(y0) * in_w + x1) * 3u + c]);
                const float v10 = static_cast<float>(rgb[(static_cast<size_t>(y1) * in_w + x0) * 3u + c]);
                const float v11 = static_cast<float>(rgb[(static_cast<size_t>(y1) * in_w + x1) * 3u + c]);
                const float top = v00 + (v01 - v00) * wx;
                const float bot = v10 + (v11 - v10) * wx;
                const float px = top + (bot - top) * wy;
                const float norm = (px / 255.0f - 0.5f) / 0.5f;
                chw[(static_cast<size_t>(c) * rh + y) * rw + x] = norm;
            }
        }
    }

    // Patchify matching image_processing_lfm3_vl.py:
    // [gh/M, gw/M, M, M, C, T, P, P] -> [gh*gw, C*T*P*P]
    const int gh = rh / P;
    const int gw = rw / P;
    const int N = gh * gw;
    const int patch_dim = C * T * P * P;
    out_pixels_bf16.assign(static_cast<size_t>(N) * static_cast<size_t>(patch_dim), 0u);
    const int mh_cnt = gh / M;
    const int mw_cnt = gw / M;
    size_t tok = 0;
    for (int mh = 0; mh < mh_cnt; ++mh) {
        for (int mw = 0; mw < mw_cnt; ++mw) {
            for (int sh = 0; sh < M; ++sh) {
                for (int sw = 0; sw < M; ++sw) {
                    const int gy = mh * M + sh;
                    const int gx = mw * M + sw;
                    uint16_t* dst = out_pixels_bf16.data() + tok * static_cast<size_t>(patch_dim);
                    size_t off = 0;
                    for (int c = 0; c < C; ++c) {
                        for (int t = 0; t < T; ++t) {
                            (void)t;
                            for (int py = 0; py < P; ++py) {
                                const int iy = gy * P + py;
                                for (int px = 0; px < P; ++px) {
                                    const int ix = gx * P + px;
                                    dst[off++] = f32_to_bf16_rn(chw[(static_cast<size_t>(c) * rh + iy) * rw + ix]);
                                }
                            }
                        }
                    }
                    ++tok;
                }
            }
        }
    }
    out_grid_h = gh;
    out_grid_w = gw;
    return Status::ok();
}

Lfm3VisionRunner::~Lfm3VisionRunner() {
    free_grid_buffers();
#if defined(LOOM_HAS_HIP)
    if (stream_) {
        (void)hipStreamDestroy(static_cast<hipStream_t>(stream_));
        stream_ = nullptr;
    }
#endif
}

void Lfm3VisionRunner::free_grid_buffers() {
#if defined(LOOM_HAS_HIP)
    if (d_pixels_) { (void)hipFree(d_pixels_); d_pixels_ = nullptr; }
    if (d_pos_ids_) { (void)hipFree(d_pos_ids_); d_pos_ids_ = nullptr; }
    if (d_cos_) { (void)hipFree(d_cos_); d_cos_ = nullptr; }
    if (d_sin_) { (void)hipFree(d_sin_); d_sin_ = nullptr; }
#endif
    cached_gh_ = 0;
    cached_gw_ = 0;
    in_indices_.clear();
    in_ptrs_.clear();
}

Status Lfm3VisionRunner::load(
    const std::string& vloom_path, const LoomContainer& text_loom,
    const OpsetRegistry& opset, const KernelRegistry& kernels,
    const std::string& target_arch, int device_index) {
#if !defined(LOOM_HAS_HIP)
    (void)vloom_path; (void)text_loom; (void)opset; (void)kernels; (void)target_arch; (void)device_index;
    return Status::error(StatusCode::Unsupported, "Lfm3VisionRunner requires HIP");
#else
    auto vl = std::make_unique<LoomContainer>();
    if (Status st = LoomContainer::open_and_load_file(vloom_path, *vl); !st) return st;
    if (Status st = vl->validate_companion(text_loom); !st) return st;
    if (Status st = Lfm3VisionConfig::from_loom(*vl, vcfg_); !st) return st;
    vloom_ = std::move(vl);
    opset_ = &opset;
    kernels_ = &kernels;
    target_arch_ = target_arch;
    dev_idx_ = device_index;
    summary_ = vloom_path + " (role=" + vloom_->role() + ", tensors=" +
               std::to_string(vloom_->tensor_count()) + ")";
    loaded_ = true;
    return Status::ok();
#endif
}

Status Lfm3VisionRunner::encode_image_bytes(
    const uint8_t* data, size_t size,
    std::vector<uint16_t>& out_embeds_bf16,
    int& out_num_tokens,
    int min_pixels, int max_pixels) {
#if !defined(LOOM_HAS_HIP)
    (void)data; (void)size; (void)out_embeds_bf16; (void)out_num_tokens; (void)min_pixels; (void)max_pixels;
    return Status::error(StatusCode::Unsupported, "Lfm3VisionRunner requires HIP");
#else
    if (!loaded_ || !vloom_ || !opset_ || !kernels_) {
        return Status::error(StatusCode::InvalidArg, "vision runner not loaded");
    }
    int img_w = 0, img_h = 0;
    std::vector<uint8_t> rgb;
    if (Status st = decode_image_rgb(data, size, img_w, img_h, rgb); !st) return st;

    int gh = 0, gw = 0;
    std::vector<uint16_t> pix_bf16;
    if (Status st = preprocess_lfm3_image_bf16(rgb.data(), img_w, img_h, vcfg_, min_pixels, max_pixels, gh, gw, pix_bf16); !st) return st;

    if (dev_idx_ >= 0 && hipSetDevice(dev_idx_) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "vision hipSetDevice failed");
    }
    if (!stream_) {
        hipStream_t st = nullptr;
        if (hipStreamCreate(&st) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "vision hipStreamCreate failed");
        }
        stream_ = st;
    }

    const int N = gh * gw;
    const int D = static_cast<int>(vcfg_.hidden_size / vcfg_.num_attention_heads);
    const int pdim = static_cast<int>(vcfg_.in_channels * vcfg_.temporal_patch_size * vcfg_.patch_size * vcfg_.patch_size);
    const int ds = static_cast<int>(vcfg_.downsample_factor);
    out_num_tokens = N / (ds * ds);

    if (gh != cached_gh_ || gw != cached_gw_) {
        free_grid_buffers();
        const size_t pix_bytes = static_cast<size_t>(N) * pdim * sizeof(uint16_t);
        const size_t pos_bytes = static_cast<size_t>(N) * sizeof(int32_t);
        const size_t cs_bytes = static_cast<size_t>(N) * (D / 2) * sizeof(uint16_t);
        if (hipMalloc(&d_pixels_, pix_bytes) != hipSuccess ||
            hipMalloc(&d_pos_ids_, pos_bytes) != hipSuccess ||
            hipMalloc(&d_cos_, cs_bytes) != hipSuccess ||
            hipMalloc(&d_sin_, cs_bytes) != hipSuccess) {
            free_grid_buffers();
            return Status::error(StatusCode::OutOfMemory, "failed allocating LFM3 vision input buffers");
        }
        std::vector<int32_t> pos(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) pos[static_cast<size_t>(i)] = i;
        std::vector<uint16_t> hcos, hsin;
        build_lfm3_vision_axial_rope_bf16(gh, gw, static_cast<int>(vcfg_.spatial_merge_size), D, vcfg_.rope_theta, hcos, hsin);
        if (hipMemcpy(d_pos_ids_, pos.data(), pos_bytes, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_cos_, hcos.data(), cs_bytes, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_sin_, hsin.data(), cs_bytes, hipMemcpyHostToDevice) != hipSuccess) {
            free_grid_buffers();
            return Status::error(StatusCode::BackendError, "failed uploading LFM3 vision RoPE/pos buffers");
        }

        Graph g;
        std::vector<VisionInputBind> binds;
        if (Status st = build_lfm3_vision_graph(*opset_, vcfg_, *vloom_, vloom_.get(), gh, gw,
                                                d_pixels_, d_pos_ids_, d_cos_, d_sin_, g, binds); !st) {
            free_grid_buffers();
            return st;
        }
        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = target_arch_;
        opts.enable_hip_graph = false;
        if (Status st = Executable::compile(g, *opset_, *kernels_, opts, exec_); !st) {
            free_grid_buffers();
            return st;
        }
        in_indices_.reserve(binds.size());
        in_ptrs_.reserve(binds.size());
        for (const auto& b : binds) {
            in_indices_.push_back(b.input_index);
            in_ptrs_.push_back(b.device_ptr);
        }
        cached_gh_ = gh;
        cached_gw_ = gw;
    }

    const size_t pix_bytes = pix_bf16.size() * sizeof(uint16_t);
    if (hipMemcpyAsync(d_pixels_, pix_bf16.data(), pix_bytes, hipMemcpyHostToDevice,
                       static_cast<hipStream_t>(stream_)) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "failed uploading LFM3 vision pixels");
    }

    const size_t out_elems = static_cast<size_t>(out_num_tokens) * static_cast<size_t>(vcfg_.text_hidden_size);
    const size_t out_bytes = out_elems * sizeof(uint16_t);
    void* d_out = nullptr;
    if (hipMalloc(&d_out, out_bytes) != hipSuccess) {
        return Status::error(StatusCode::OutOfMemory, "failed allocating LFM3 vision output buffer");
    }
    Bindings bindings(exec_);
    for (size_t i = 0; i < in_indices_.size(); ++i) {
        if (Status st = bindings.set_input(in_indices_[i], in_ptrs_[i]); !st) {
            (void)hipFree(d_out);
            return st;
        }
    }
    if (Status st = bindings.set_output(0u, d_out); !st) {
        (void)hipFree(d_out);
        return st;
    }
    if (Status st = exec_.run(bindings, stream_); !st) {
        (void)hipFree(d_out);
        return st;
    }
    out_embeds_bf16.resize(out_elems);
    hipError_t he = hipMemcpyAsync(out_embeds_bf16.data(), d_out, out_bytes, hipMemcpyDeviceToHost,
                                   static_cast<hipStream_t>(stream_));
    if (he == hipSuccess) he = hipStreamSynchronize(static_cast<hipStream_t>(stream_));
    (void)hipFree(d_out);
    if (he != hipSuccess) {
        out_embeds_bf16.clear();
        return Status::error(StatusCode::BackendError, "failed copying LFM3 vision embeddings to host");
    }
    return Status::ok();
#endif
}

} // namespace loom
