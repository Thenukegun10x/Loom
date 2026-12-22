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

    return registry.register_op(std::move(s));
}

} // namespace loom
