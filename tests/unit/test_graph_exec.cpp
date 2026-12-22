#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

using namespace loom;

namespace {

int g_init_calls = 0;
int g_unload_calls = 0;
int g_add_default_calls = 0;
int g_add_override_calls = 0;

void mock_init() { ++g_init_calls; }
void mock_unload() { ++g_unload_calls; }

Status cpu_copy_f32(void* const* bufs, const LaunchContext& ctx) {
    size_t n = 0;
    if (Status st = ctx.inputs[0].byte_size(n); !st) return st;
    std::memcpy(bufs[1], bufs[0], n);
    return Status::ok();
}

Status cpu_add_f32_impl(void* const* bufs, const LaunchContext& ctx, int* counter) {
    ++(*counter);
    size_t n = 0;
    if (Status st = ctx.inputs[0].numel(n); !st) return st;
    const auto* a = static_cast<const float*>(bufs[0]);
    const auto* b = static_cast<const float*>(bufs[1]);
    auto* y = static_cast<float*>(bufs[2]);
    for (size_t i = 0; i < n; ++i) y[i] = a[i] + b[i];
    return Status::ok();
}

Status cpu_add_f32_default(void* const* bufs, const LaunchContext& ctx) {
    return cpu_add_f32_impl(bufs, ctx, &g_add_default_calls);
}

Status cpu_add_f32_override(void* const* bufs, const LaunchContext& ctx) {
    return cpu_add_f32_impl(bufs, ctx, &g_add_override_calls);
}

Status cpu_silu_mul_f32(void* const* bufs, const LaunchContext& ctx) {
    size_t n = 0;
    if (Status st = ctx.inputs[0].numel(n); !st) return st;
    const auto* g = static_cast<const float*>(bufs[0]);
    const auto* u = static_cast<const float*>(bufs[1]);
    auto* y = static_cast<float*>(bufs[2]);
    for (size_t i = 0; i < n; ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-g[i]));
        y[i] = (g[i] * sig) * u[i];
    }
    return Status::ok();
}

Status cpu_rmsnorm_f32(void* const* bufs, const LaunchContext& ctx) {
    const TensorDesc& xd = ctx.inputs[0];
    const int64_t cols = xd.dims[xd.rank - 1];
    size_t total = 0;
    if (Status st = xd.numel(total); !st) return st;
    const int64_t rows = static_cast<int64_t>(total) / cols;
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const auto* x = static_cast<const float*>(bufs[0]);
    const auto* w = static_cast<const float*>(bufs[1]);
    auto* y = static_cast<float*>(bufs[2]);
    for (int64_t r = 0; r < rows; ++r) {
        float ss = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
            const float v = x[r * cols + c];
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(cols) + eps);
        for (int64_t c = 0; c < cols; ++c) {
            y[r * cols + c] = x[r * cols + c] * inv * w[c];
        }
    }
    return Status::ok();
}

Status cpu_linear_f32(void* const* bufs, const LaunchContext& ctx) {
    const TensorDesc& xd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[1];
    const bool trans_b = ctx.attrs->get_bool("trans_b", true);
    const int64_t m = xd.dims[0];
    const int64_t k = xd.dims[1];
    const int64_t n = trans_b ? wd.dims[0] : wd.dims[1];
    const bool has_bias = (ctx.num_inputs == 3);
    const auto* x = static_cast<const float*>(bufs[0]);
    const auto* w = static_cast<const float*>(bufs[1]);
    const auto* b = has_bias ? static_cast<const float*>(bufs[2]) : nullptr;
    auto* y = static_cast<float*>(bufs[ctx.num_inputs]);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            float acc = has_bias ? b[j] : 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                const float wval = trans_b ? w[j * k + p] : w[p * n + j];
                acc += x[i * k + p] * wval;
            }
            y[i * n + j] = acc;
        }
    }
    return Status::ok();
}

void register_cpu_ref_kernels(const OpsetRegistry& opset, KernelRegistry& kr) {
    auto add_k = [&](const char* name, const char* variant, KernelLaunchFn fn,
                     std::vector<DType> in_dt, std::vector<DType> out_dt, int prio,
                     bool with_hooks = false) {
        const OpSchema* s = opset.resolve("core", name, 1);
        CHECK(s != nullptr);
        KernelEntry e;
        e.op_id = s->id;
        e.op_qualified_name = s->qualified_name();
        e.variant_id = variant;
        e.arch = "cpu";
        e.backend = Backend::CpuRef;
        e.device = DeviceType::Cpu;
        e.input_dtypes = std::move(in_dt);
        e.output_dtypes = std::move(out_dt);
        e.priority = prio;
        e.launch = fn;
        if (with_hooks) {
            e.init_module = mock_init;
            e.unload_module = mock_unload;
        }
        CHECK(kr.register_kernel(std::move(e)).is_ok());
    };

    add_k("copy", "cpu_copy_f32", cpu_copy_f32, {DType::FP32}, {DType::FP32}, 10, true);
    add_k("add", "cpu_add_f32_default", cpu_add_f32_default, {DType::FP32, DType::FP32}, {DType::FP32}, 10);
    add_k("add", "cpu_add_f32_override", cpu_add_f32_override, {DType::FP32, DType::FP32}, {DType::FP32}, 1);
    add_k("silu_mul", "cpu_silu_mul_f32", cpu_silu_mul_f32, {DType::FP32, DType::FP32}, {DType::FP32}, 10);
    add_k("rmsnorm", "cpu_rmsnorm_f32", cpu_rmsnorm_f32, {DType::FP32, DType::FP32}, {DType::FP32}, 10);
    add_k("linear", "cpu_linear_f32_nobias", cpu_linear_f32, {DType::FP32, DType::FP32}, {DType::FP32}, 10);
}

} // namespace

int main() {
    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());

    {
        KernelRegistry kernels;
        register_cpu_ref_kernels(opset, kernels);
        kernels.init_modules();
        CHECK(g_init_calls == 1);

        // Build an MLP-style block graph + one dead pure node:
        //   norm = rmsnorm(x, nw)
        //   gate = linear(norm, wg)
        //   up   = linear(norm, wu)
        //   dead = add(gate, up)         <-- must be pruned by DCE!
        //   act  = silu_mul(gate, up)
        //   down = linear(act, wd)
        //   out  = add(x, down)
        constexpr int64_t M = 2, H = 4, I = 6;
        GraphBuilder gb(opset, "core", 1);
        uint32_t x = 0, nw = 0, wg = 0, wu = 0, wd = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {M, H}), x).is_ok());
        CHECK(gb.add_input("nw", TensorDesc::make_dense(DType::FP32, {H}), nw).is_ok());
        CHECK(gb.add_input("wg", TensorDesc::make_dense(DType::FP32, {I, H}), wg).is_ok());
        CHECK(gb.add_input("wu", TensorDesc::make_dense(DType::FP32, {I, H}), wu).is_ok());
        CHECK(gb.add_input("wd", TensorDesc::make_dense(DType::FP32, {H, I}), wd).is_ok());

        std::vector<uint32_t> nrm, gate, up, dead, act, down, out;
        CHECK(gb.add_node("core", "rmsnorm", {x, nw}, 1, {}, {}, nrm).is_ok());
        CHECK(gb.add_node("core", "linear", {nrm[0], wg}, 1, {}, {}, gate).is_ok());
        CHECK(gb.add_node("core", "linear", {nrm[0], wu}, 1, {}, {}, up).is_ok());
        CHECK(gb.add_node("core", "add", {gate[0], up[0]}, 1, {}, {}, dead).is_ok());
        CHECK(gb.add_node("core", "silu_mul", {gate[0], up[0]}, 1, {}, {}, act).is_ok());
        CHECK(gb.add_node("core", "linear", {act[0], wd}, 1, {}, {}, down).is_ok());
        CHECK(gb.add_node("core", "add", {x, down[0]}, 1, {}, {}, out).is_ok());
        CHECK(gb.mark_output(out[0], "y").is_ok());

        Graph g;
        CHECK(gb.finalize(g).is_ok());
        CHECK(g.nodes.size() == 7);

        CompileOptions opts;
        opts.device = DeviceType::Cpu;
        opts.preferred_backend = Backend::Auto;
        opts.enable_hip_graph = false;

        Executable exec;
        CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        // Dead `add` node must be pruned: 6 live nodes remain.
        CHECK(exec.node_count() == 6);
        CHECK(exec.arena_bytes() > 0);

        // Verify readable IR & execution plan dumps.
        const std::string g_ir = g.dump();
        const std::string e_ir = exec.dump();
        CHECK(g_ir.find("graph @core(opset=v1)") != std::string::npos);
        CHECK(g_ir.find("core.rmsnorm@v1") != std::string::npos);
        CHECK(g_ir.find("core.silu_mul@v1") != std::string::npos);
        CHECK(e_ir.find("arena:") != std::string::npos);
        CHECK(e_ir.find("schedule:") != std::string::npos);
        CHECK(e_ir.find("cpu_ref:cpu_rmsnorm_f32") != std::string::npos);
        CHECK(e_ir.find("ext_in[0]") != std::string::npos);
        CHECK(e_ir.find("ext_out[0]") != std::string::npos);
        // Dead node n3 must not appear in compiled schedule.
        CHECK(e_ir.find("(n3)") == std::string::npos);
        std::printf("\n%s\n%s\n", g_ir.c_str(), e_ir.c_str());

        // Input data.
        std::vector<float> vx = {0.5f, -1.0f, 2.0f, 0.25f, -0.5f, 1.5f, 0.0f, 1.0f};
        std::vector<float> vnw = {1.0f, 1.2f, 0.8f, 1.0f};
        std::vector<float> vwg(I * H), vwu(I * H), vwd(H * I);
        for (size_t i = 0; i < vwg.size(); ++i) {
            vwg[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
            vwu[i] = 0.04f * static_cast<float>(static_cast<int>(i % 5) - 2);
            vwd[i] = 0.03f * static_cast<float>(static_cast<int>(i % 6) - 2);
        }
        std::vector<float> vy_graph(M * H, 0.0f);

        Bindings b(exec);
        CHECK(b.set_input(0, vx.data()).is_ok());
        CHECK(b.set_input(1, vnw.data()).is_ok());
        CHECK(b.set_input(2, vwg.data()).is_ok());
        CHECK(b.set_input(3, vwu.data()).is_ok());
        CHECK(b.set_input(4, vwd.data()).is_ok());
        CHECK(b.set_output(0, vy_graph.data()).is_ok());

        g_add_default_calls = 0;
        g_add_override_calls = 0;
        CHECK(exec.run(b, nullptr).is_ok());
        CHECK(g_add_default_calls == 1);
        CHECK(g_add_override_calls == 0);
        CHECK(exec.launch_count() == 1);

        // Run the exact same sequence through EagerRunner and assert identical output!
        EagerRunner eager(opset, kernels, "cpu");
        std::vector<float> enrm(M * H), egate(M * I), eup(M * I), eact(M * I), edown(M * H), ey(M * H);
        const TensorDesc d_mh = TensorDesc::make_dense(DType::FP32, {M, H});
        const TensorDesc d_h = TensorDesc::make_dense(DType::FP32, {H});
        const TensorDesc d_ih = TensorDesc::make_dense(DType::FP32, {I, H});
        const TensorDesc d_hi = TensorDesc::make_dense(DType::FP32, {H, I});
        const TensorDesc d_mi = TensorDesc::make_dense(DType::FP32, {M, I});

        void* p1_in[] = {vx.data(), vnw.data()}; void* p1_out[] = {enrm.data()};
        CHECK(eager.run_op("core", "rmsnorm", 1, DeviceType::Cpu, Backend::Auto, {},
                           {d_mh, d_h}, p1_in, {d_mh}, p1_out, nullptr).is_ok());
        void* p2_in[] = {enrm.data(), vwg.data()}; void* p2_out[] = {egate.data()};
        CHECK(eager.run_op("core", "linear", 1, DeviceType::Cpu, Backend::Auto, {},
                           {d_mh, d_ih}, p2_in, {d_mi}, p2_out, nullptr).is_ok());
        void* p3_in[] = {enrm.data(), vwu.data()}; void* p3_out[] = {eup.data()};
        CHECK(eager.run_op("core", "linear", 1, DeviceType::Cpu, Backend::Auto, {},
                           {d_mh, d_ih}, p3_in, {d_mi}, p3_out, nullptr).is_ok());
        void* p4_in[] = {egate.data(), eup.data()}; void* p4_out[] = {eact.data()};
        CHECK(eager.run_op("core", "silu_mul", 1, DeviceType::Cpu, Backend::Auto, {},
                           {d_mi, d_mi}, p4_in, {d_mi}, p4_out, nullptr).is_ok());
        void* p5_in[] = {eact.data(), vwd.data()}; void* p5_out[] = {edown.data()};
        CHECK(eager.run_op("core", "linear", 1, DeviceType::Cpu, Backend::Auto, {},
                           {d_mi, d_hi}, p5_in, {d_mh}, p5_out, nullptr).is_ok());
        void* p6_in[] = {vx.data(), edown.data()}; void* p6_out[] = {ey.data()};
        CHECK(eager.run_op("core", "add", 1, DeviceType::Cpu, Backend::Auto, {},
                           {d_mh, d_mh}, p6_in, {d_mh}, p6_out, nullptr).is_ok());

        for (size_t i = 0; i < vy_graph.size(); ++i) {
            CHECK_NEAR(vy_graph[i], ey[i], 1e-6);
        }

        // Rebind external output buffer without recompiling.
        std::vector<float> vy_rebound(M * H, -99.0f);
        CHECK(b.set_output(0, vy_rebound.data()).is_ok());
        CHECK(exec.run(b, nullptr).is_ok());
        for (size_t i = 0; i < vy_rebound.size(); ++i) {
            CHECK_NEAR(vy_rebound[i], ey[i], 1e-6);
        }

        // Test DispatchTable override selects lower-priority variant.
        DispatchTable dt;
        dt.set_winner({"core.add@v1", "fp32,fp32->fp32", "*", "*"}, "cpu_add_f32_override");
        kernels.set_dispatch_table(std::move(dt));
        Executable exec2;
        CHECK(Executable::compile(g, opset, kernels, opts, exec2).is_ok());
        g_add_default_calls = 0;
        g_add_override_calls = 0;
        CHECK(exec2.run(b, nullptr).is_ok());
        CHECK(g_add_default_calls == 0);
        CHECK(g_add_override_calls == 1);

        // Test DispatchTable JSON loader (dispatch_v1.json format).
        {
            const std::string tmp_json = "test_dispatch_tmp.json";
            {
                std::ofstream out(tmp_json, std::ios::binary);
                CHECK(static_cast<bool>(out));
                const char* body =
                    "{\n"
                    "  \"schema_version\": 1,\n"
                    "  \"entries\": [\n"
                    "    {\"op\": \"core.add@v1\", \"in_dtypes\": [\"fp32\", \"fp32\"], "
                    "\"out_dtypes\": [\"fp32\"], \"shape_key\": \"*\", \"attrs_key\": \"*\", "
                    "\"winner_variant\": \"cpu_add_f32_override\"}\n"
                    "  ]\n"
                    "}\n";
                out << body;
            }
            CHECK(kernels.load_dispatch_table(tmp_json).is_ok());
            Executable exec3;
            CHECK(Executable::compile(g, opset, kernels, opts, exec3).is_ok());
            g_add_default_calls = 0;
            g_add_override_calls = 0;
            CHECK(exec3.run(b, nullptr).is_ok());
            CHECK(g_add_default_calls == 0);
            CHECK(g_add_override_calls == 1);
            std::remove(tmp_json.c_str());
        }

        // Test cycle rejection in Graph::validate().
        Graph cyc;
        cyc.opset_version = 1;
        TensorInfo ti0; ti0.id = 0; ti0.desc = d_mh;
        TensorInfo ti1; ti1.id = 1; ti1.desc = d_mh;
        cyc.tensors = {ti0, ti1};
        const OpSchema* copy_s = opset.resolve("core", "copy", 1);
        GraphNode n0; n0.node_index = 0; n0.op_id = copy_s->id; n0.domain = "core"; n0.op_name = "copy";
        n0.since_version = 1; n0.qualified_name = copy_s->qualified_name(); n0.inputs = {1}; n0.outputs = {0};
        GraphNode n1; n1.node_index = 1; n1.op_id = copy_s->id; n1.domain = "core"; n1.op_name = "copy";
        n1.since_version = 1; n1.qualified_name = copy_s->qualified_name(); n1.inputs = {0}; n1.outputs = {1};
        cyc.nodes = {n0, n1};
        cyc.output_ids = {1};
        Status cst = cyc.validate(opset);
        CHECK(!cst.is_ok());
        CHECK(cst.code == StatusCode::GraphError);
    }

    // KernelRegistry destructor calls unload_modules().
    CHECK(g_unload_calls == 1);

    // Arch priority test: exact arch "gfx1201" beats "any".
    {
        KernelRegistry kr;
        const OpSchema* s = opset.resolve("core", "copy", 1);
        KernelEntry any_k;
        any_k.op_id = s->id; any_k.variant_id = "any_copy"; any_k.arch = "any";
        any_k.backend = Backend::FlyDsl; any_k.device = DeviceType::Hip; any_k.priority = 100;
        any_k.launch = cpu_copy_f32;
        KernelEntry exact_k = any_k;
        exact_k.variant_id = "gfx1201_copy"; exact_k.arch = "gfx1201"; exact_k.priority = 1;
        CHECK(kr.register_kernel(any_k).is_ok());
        CHECK(kr.register_kernel(exact_k).is_ok());
        KernelMatchQuery q;
        q.op_id = s->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.preferred_backend = Backend::Auto;
        const KernelEntry* picked = kr.select(q, s->qualified_name());
        CHECK(picked != nullptr && picked->variant_id == "gfx1201_copy");

        // Backend filter picks HIP escape hatch when requested.
        KernelEntry hip_k = any_k;
        hip_k.variant_id = "hip_copy"; hip_k.arch = "gfx1201"; hip_k.backend = Backend::Hip;
        CHECK(kr.register_kernel(hip_k).is_ok());
        q.preferred_backend = Backend::Hip;
        picked = kr.select(q, s->qualified_name());
        CHECK(picked != nullptr && picked->variant_id == "hip_copy");
    }

    TEST_MAIN_END();
}
