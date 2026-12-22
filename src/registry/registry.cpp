#include "loom/registry.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace loom {

namespace {

std::string trim(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

bool dtypes_match(const std::vector<DType>& pattern, const std::vector<TensorDesc>* actual) {
    if (pattern.empty()) return true;
    if (!actual || pattern.size() != actual->size()) return false;
    for (size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] != (*actual)[i].dtype) return false;
    }
    return true;
}

} // namespace

std::string DispatchTable::compose_key(std::string_view op_qname, std::string_view dtypes_key,
                                       std::string_view shape_key, std::string_view attrs_key) {
    std::string k;
    k.reserve(op_qname.size() + dtypes_key.size() + shape_key.size() + attrs_key.size() + 3);
    k.append(op_qname);
    k.push_back('|');
    k.append(dtypes_key);
    k.push_back('|');
    k.append(shape_key);
    k.push_back('|');
    k.append(attrs_key);
    return k;
}

std::string DispatchTable::make_dtypes_key(const std::vector<TensorDesc>& inputs,
                                           const std::vector<TensorDesc>& outputs) {
    std::ostringstream oss;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (i > 0) oss << ',';
        oss << dtype_name(inputs[i].dtype);
    }
    oss << "->";
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (i > 0) oss << ',';
        oss << dtype_name(outputs[i].dtype);
    }
    return oss.str();
}

std::string DispatchTable::make_shape_key(const std::vector<TensorDesc>& inputs) {
    std::ostringstream oss;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (i > 0) oss << ';';
        for (uint32_t d = 0; d < inputs[i].rank; ++d) {
            if (d > 0) oss << 'x';
            oss << inputs[i].dims[d];
        }
    }
    return oss.str();
}

void DispatchTable::set_winner(const DispatchOverrideKey& key, std::string variant_id) {
    entries_.insert_or_assign(
        compose_key(key.op_qualified_name, key.dtypes_key, key.shape_key, key.attrs_key),
        std::move(variant_id));
}

std::string_view DispatchTable::lookup(const KernelMatchQuery& query, std::string_view op_qualified_name) const {
    if (entries_.empty() || op_qualified_name.empty()) return {};
    const std::string dtypes_key = (query.inputs && query.outputs)
        ? make_dtypes_key(*query.inputs, *query.outputs)
        : std::string{};
    const std::string shape_key = query.inputs ? make_shape_key(*query.inputs) : std::string{};
    const std::string attrs_key = query.attrs ? query.attrs->canonical_key() : std::string{};

    // Most specific -> wildcard fallback.
    const std::string exact = compose_key(op_qualified_name, dtypes_key, shape_key, attrs_key);
    if (auto it = entries_.find(exact); it != entries_.end()) return it->second;

    const std::string no_attrs = compose_key(op_qualified_name, dtypes_key, shape_key, "*");
    if (auto it = entries_.find(no_attrs); it != entries_.end()) return it->second;

    const std::string any_shape = compose_key(op_qualified_name, dtypes_key, "*", "*");
    if (auto it = entries_.find(any_shape); it != entries_.end()) return it->second;

    return {};
}

namespace {

std::string extract_json_str(const std::string& obj, const std::string& field) {
    const std::string needle = "\"" + field + "\"";
    const size_t pos = obj.find(needle);
    if (pos == std::string::npos) return {};
    const size_t colon = obj.find(':', pos + needle.size());
    if (colon == std::string::npos) return {};
    const size_t q1 = obj.find('"', colon + 1);
    if (q1 == std::string::npos) return {};
    std::string out;
    for (size_t i = q1 + 1; i < obj.size(); ++i) {
        if (obj[i] == '\\' && i + 1 < obj.size()) {
            out.push_back(obj[++i]);
        } else if (obj[i] == '"') {
            return out;
        } else {
            out.push_back(obj[i]);
        }
    }
    return {};
}

std::string extract_json_dtypes_array(const std::string& obj, const std::string& field) {
    const std::string needle = "\"" + field + "\"";
    const size_t pos = obj.find(needle);
    if (pos == std::string::npos) return {};
    const size_t lb = obj.find('[', pos + needle.size());
    const size_t rb = obj.find(']', lb == std::string::npos ? pos : lb + 1);
    if (lb == std::string::npos || rb == std::string::npos) return {};
    std::vector<std::string> items;
    size_t cur = lb + 1;
    while (cur < rb) {
        const size_t q1 = obj.find('"', cur);
        if (q1 == std::string::npos || q1 >= rb) break;
        const size_t q2 = obj.find('"', q1 + 1);
        if (q2 == std::string::npos || q2 >= rb) break;
        items.push_back(obj.substr(q1 + 1, q2 - q1 - 1));
        cur = q2 + 1;
    }
    std::string joined;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) joined.push_back(',');
        joined.append(items[i]);
    }
    return joined;
}

Status parse_dispatch_json(const std::string& text, std::unordered_map<std::string, std::string>& out) {
    const size_t entries_pos = text.find("\"entries\"");
    if (entries_pos == std::string::npos) {
        return Status::error(StatusCode::InvalidArg, "dispatch JSON missing \"entries\" array");
    }
    const size_t arr_start = text.find('[', entries_pos);
    if (arr_start == std::string::npos) {
        return Status::error(StatusCode::InvalidArg, "dispatch JSON malformed \"entries\" array");
    }

    // Walk top-level objects inside entries[].
    int depth = 0;
    size_t obj_start = std::string::npos;
    bool in_str = false;
    bool escaped = false;
    size_t arr_end = std::string::npos;
    for (size_t i = arr_start; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_str) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (ch == '"') {
            in_str = true;
            continue;
        }
        if (ch == '{') {
            if (depth == 1) obj_start = i;
            ++depth;
        } else if (ch == '}') {
            --depth;
            if (depth == 1 && obj_start != std::string::npos) {
                const std::string obj = text.substr(obj_start, i - obj_start + 1);
                const std::string op = extract_json_str(obj, "op");
                std::string dtypes = extract_json_str(obj, "dtypes_key");
                if (dtypes.empty()) {
                    const std::string in_d = extract_json_dtypes_array(obj, "in_dtypes");
                    const std::string out_d = extract_json_dtypes_array(obj, "out_dtypes");
                    if (!in_d.empty() || !out_d.empty()) {
                        dtypes = in_d + "->" + out_d;
                    }
                }
                const std::string shape = extract_json_str(obj, "shape_key");
                const std::string attrs = extract_json_str(obj, "attrs_key");
                const std::string winner = extract_json_str(obj, "winner_variant");
                if (op.empty() || dtypes.empty() || winner.empty()) {
                    return Status::error(StatusCode::InvalidArg, "dispatch JSON entry missing op/dtypes/winner_variant");
                }
                const std::string key = op + "|" + dtypes + "|" + (shape.empty() ? "*" : shape) + "|" +
                                        (attrs.empty() ? "*" : attrs);
                out.insert_or_assign(key, winner);
                obj_start = std::string::npos;
            }
        } else if (ch == '[') {
            ++depth;
        } else if (ch == ']') {
            --depth;
            if (depth == 0) {
                arr_end = i;
                break;
            }
        }
    }
    if (arr_end == std::string::npos) {
        return Status::error(StatusCode::InvalidArg, "dispatch JSON unterminated \"entries\" array");
    }
    return Status::ok();
}

} // namespace

Status DispatchTable::load_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return Status::error(StatusCode::NotFound, "failed to open dispatch table: " + path);
    }
    std::ostringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();
    const std::string trimmed = trim(text);
    if (trimmed.empty()) return Status::ok();

    if (trimmed.front() == '{') {
        std::unordered_map<std::string, std::string> parsed;
        if (Status st = parse_dispatch_json(text, parsed); !st) return st;
        for (auto& [k, v] : parsed) entries_.insert_or_assign(std::move(k), std::move(v));
        return Status::ok();
    }

    // Legacy line format: op_qname|dtypes_key|shape_key|attrs_key = variant_id
    std::istringstream iss(text);
    std::string line;
    size_t line_no = 0;
    while (std::getline(iss, line)) {
        ++line_no;
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        const size_t eq = t.find('=');
        if (eq == std::string::npos) {
            return Status::error(StatusCode::InvalidArg,
                                 "dispatch table syntax error at line " + std::to_string(line_no));
        }
        const std::string lhs = trim(std::string_view(t).substr(0, eq));
        const std::string rhs = trim(std::string_view(t).substr(eq + 1));
        if (lhs.empty() || rhs.empty()) {
            return Status::error(StatusCode::InvalidArg,
                                 "dispatch table empty key/value at line " + std::to_string(line_no));
        }
        entries_.insert_or_assign(lhs, rhs);
    }
    return Status::ok();
}

KernelRegistry::~KernelRegistry() {
    unload_modules();
}

Status KernelRegistry::register_kernel(KernelEntry entry) {
    if (entry.op_id == kInvalidOpId || entry.variant_id.empty() || entry.launch == nullptr) {
        return Status::error(StatusCode::InvalidArg, "kernel entry requires op_id, variant_id, and launch fn");
    }
    for (const auto& existing : kernels_) {
        if (existing.op_id == entry.op_id && existing.arch == entry.arch &&
            existing.variant_id == entry.variant_id && existing.device == entry.device) {
            return Status::error(StatusCode::InvalidArg,
                                 "duplicate kernel variant: " + entry.variant_id);
        }
    }
    const size_t idx = kernels_.size();
    const OpId op_id = entry.op_id;
    kernels_.push_back(std::move(entry));
    by_op_[op_id].push_back(idx);
    return Status::ok();
}

void KernelRegistry::set_dispatch_table(DispatchTable table) {
    dispatch_ = std::move(table);
}

Status KernelRegistry::load_dispatch_table(const std::string& path) {
    DispatchTable next;
    if (Status st = next.load_file(path); !st) return st;
    dispatch_ = std::move(next);
    return Status::ok();
}

bool KernelRegistry::matches(const KernelEntry& k, const KernelMatchQuery& q) const {
    if (k.op_id != q.op_id) return false;
    if (k.device != q.device) return false;
    if (q.preferred_backend != Backend::Auto && k.backend != q.preferred_backend) return false;
    if (k.arch != "any" && k.arch != q.arch) return false;
    if (!dtypes_match(k.input_dtypes, q.inputs)) return false;
    if (!dtypes_match(k.output_dtypes, q.outputs)) return false;
    if (k.predicate && !k.predicate(q)) return false;
    return true;
}

const KernelEntry* KernelRegistry::select(const KernelMatchQuery& query,
                                          std::string_view op_qualified_name) const {
    const auto it = by_op_.find(query.op_id);
    if (it == by_op_.end()) return nullptr;

    std::string_view qname = op_qualified_name;
    if (qname.empty() && !it->second.empty()) {
        qname = kernels_[it->second.front()].op_qualified_name;
    }

    const std::string_view winner_id = dispatch_.lookup(query, qname);
    if (!winner_id.empty()) {
        for (size_t idx : it->second) {
            const KernelEntry& k = kernels_[idx];
            if (k.variant_id == winner_id && matches(k, query)) {
                return &k;
            }
        }
    }

    // Deterministic fallback: exact arch beats "any", higher priority wins, then variant_id lexicographically.
    const KernelEntry* best = nullptr;
    for (size_t idx : it->second) {
        const KernelEntry& k = kernels_[idx];
        if (!matches(k, query)) continue;
        if (!best) {
            best = &k;
            continue;
        }
        const bool k_exact = (k.arch == query.arch);
        const bool b_exact = (best->arch == query.arch);
        if (k_exact != b_exact) {
            if (k_exact) best = &k;
            continue;
        }
        if (k.priority != best->priority) {
            if (k.priority > best->priority) best = &k;
            continue;
        }
        if (k.variant_id < best->variant_id) {
            best = &k;
        }
    }
    return best;
}

void KernelRegistry::init_modules() {
    if (modules_initialized_) return;
    for (const KernelEntry& k : kernels_) {
        if (k.init_module) k.init_module();
    }
    modules_initialized_ = true;
}

void KernelRegistry::unload_modules() {
    if (!modules_initialized_) return;
    for (auto it = kernels_.rbegin(); it != kernels_.rend(); ++it) {
        if (it->unload_module) it->unload_module();
    }
    modules_initialized_ = false;
}

} // namespace loom
