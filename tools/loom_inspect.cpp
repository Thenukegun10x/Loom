#include "loom/loom_container.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace loom;

namespace {

std::string format_flags(uint32_t flags) {
    std::string out;
    auto add = [&](const char* name) {
        if (!out.empty()) out += "|";
        out += name;
    };
    if (flags & kLoomFlagHasChecksums) add("CHECKSUMS");
    if (flags & kLoomFlagMultiShard) add("MULTI_SHARD");
    if (flags & kLoomFlagCompanionOnly) add("COMPANION_ONLY");
    if (flags & kLoomFlagVisionTower) add("VISION_TOWER");
    if (flags & kLoomFlagAudioTower) add("AUDIO_TOWER");
    return out.empty() ? "NONE" : out;
}

std::string format_meta_value(const LoomMetaValue& v) {
    switch (v.type) {
        case LoomMetaType::U64: return std::to_string(std::get<uint64_t>(v.scalar));
        case LoomMetaType::I64: return std::to_string(std::get<int64_t>(v.scalar));
        case LoomMetaType::F64: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.12g", std::get<double>(v.scalar));
            return buf;
        }
        case LoomMetaType::Bool: return std::get<bool>(v.scalar) ? "true" : "false";
        case LoomMetaType::String: return "\"" + std::get<std::string>(v.scalar) + "\"";
        case LoomMetaType::Bytes: return "<bytes len=" + std::to_string(std::get<std::vector<uint8_t>>(v.scalar).size()) + ">";
        case LoomMetaType::Array: {
            std::string s = "[";
            for (size_t i = 0; i < v.array.size(); ++i) {
                if (i > 0) s += ", ";
                if (i >= 8) { s += "...(" + std::to_string(v.array.size()) + " total)"; break; }
                s += format_meta_value(v.array[i]);
            }
            s += "]";
            return s;
        }
    }
    return "?";
}

} // namespace

int main(int argc, char** argv) {
    std::string path;
    std::string check_companion;
    bool dump_graph = false;
    bool list_tensors = false;
    bool verify_crc = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump-graph") dump_graph = true;
        else if (a == "--tensors") list_tensors = true;
        else if (a == "--verify") verify_crc = true;
        else if (a == "--check-companion" && i + 1 < argc) check_companion = argv[++i];
        else if (path.empty()) path = a;
        else {
            std::fprintf(stderr, "Usage: loom_inspect <file.loom|file.vloom|file.aloom> [--verify] [--tensors] [--dump-graph] [--check-companion <file.vloom|file.aloom>]\n");
            return 2;
        }
    }
    if (path.empty()) {
        std::fprintf(stderr, "Usage: loom_inspect <file.loom|file.vloom|file.aloom> [--verify] [--tensors] [--dump-graph] [--check-companion <file.vloom|file.aloom>]\n");
        return 2;
    }

    LoomContainer c;
    if (Status st = LoomContainer::open_file(path, c); !st) {
        std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str());
        return 1;
    }

    const LoomFileHeader& h = c.header();
    std::printf("File:          %s\n", path.c_str());
    std::printf("Format:        Loom v%u.%u (%s)\n", h.version_major, h.version_minor,
                c.is_vision_tower() ? ".vloom vision tower"
                                    : (c.is_audio_tower() ? ".aloom audio companion"
                                                          : (c.is_companion_only() ? "companion" : ".loom backbone")));
    std::printf("Flags:         0x%x (%s)\n", h.header_flags, format_flags(h.header_flags).c_str());
    std::printf("File size:     %llu bytes (%.2f MB)\n",
                static_cast<unsigned long long>(h.file_size),
                static_cast<double>(h.file_size) / (1024.0 * 1024.0));
    std::printf("Tensor align:  %u bytes\n", h.tensor_align);
    std::printf("Model UUID:    %s\n", c.model_uuid_string().c_str());
    std::printf("Role:          %s\n", c.role().c_str());

    std::printf("\nSections (%zu):\n", c.sections().size());
    for (const LoomSectionEntry& s : c.sections()) {
        std::printf("  %-4s  flags=0x%x  offset=%12llu  size=%12llu  crc32c=0x%08llx\n",
                    loom_tag_to_string(s.tag).c_str(),
                    s.flags,
                    static_cast<unsigned long long>(s.offset),
                    static_cast<unsigned long long>(s.byte_size),
                    static_cast<unsigned long long>(s.crc32c));
    }

    std::printf("\nMETA (%zu keys):\n", c.meta().size());
    std::vector<std::string> keys;
    keys.reserve(c.meta().size());
    for (const auto& [k, _v] : c.meta()) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    for (const std::string& k : keys) {
        std::printf("  %-32s = %s\n", k.c_str(), format_meta_value(*c.find_meta(k)).c_str());
    }

    if (c.tokenizer().present) {
        const auto& t = c.tokenizer();
        std::printf("\nTTOK: format=%u bos=%u eos=%u pad=%u extra_eos=%zu tokenizer_bytes=%zu chat_template_bytes=%zu\n",
                    t.format, t.bos_id, t.eos_id, t.pad_id,
                    t.extra_eos_ids.size(), t.tokenizer_payload.size(), t.chat_template.size());
    }

    if (!c.graph_json().empty()) {
        std::printf("\nGRPH: %zu bytes\n", c.graph_json().size());
        if (dump_graph) {
            std::printf("%s\n", c.graph_json().c_str());
        }
    }

    if (!c.quant_entries().empty()) {
        std::printf("\nQMET: %zu entries (%zu bytes)\n", c.quant_entries().size(), c.quant_meta_json().size());
        const LoomQuantEntry& q0 = c.quant_entries()[0];
        if (q0.codec.rfind("lloyd3nz", 0) == 0) {
            std::printf("  sample[0]: codec=INT3-G%u (%s) pack=%s rot=%s(block=%u,seed=%llu) scale=%s codebook=%s%s%s\n",
                        q0.group_size, q0.codec.c_str(), q0.pack.c_str(),
                        q0.rot_kind.empty() ? "none" : q0.rot_kind.c_str(), q0.rot_block,
                        static_cast<unsigned long long>(q0.rot_seed), q0.scale_tensor.c_str(),
                        q0.codebook_tensor.c_str(),
                        q0.smooth_tensor.empty() ? "" : " smooth=",
                        q0.smooth_tensor.empty() ? "" : q0.smooth_tensor.c_str());
        } else {
            std::printf("  sample[0]: codec=%s group=%u q=[%d,%d] offset=%d rot=%s(block=%u,seed=%llu) scale=%s\n",
                        q0.codec.c_str(), q0.group_size, q0.qmin, q0.qmax, q0.offset,
                        q0.rot_kind.empty() ? "none" : q0.rot_kind.c_str(), q0.rot_block,
                        static_cast<unsigned long long>(q0.rot_seed), q0.scale_tensor.c_str());
        }
    }

    std::printf("\nTNDX: %zu tensors\n", c.tensor_entries().size());
    if (list_tensors) {
        for (const LoomTensorEntry& te : c.tensor_entries()) {
            std::string shape = "[";
            for (uint32_t d = 0; d < te.rank; ++d) {
                if (d > 0) shape += ", ";
                shape += std::to_string(te.dims[d]);
            }
            shape += "]";
            std::printf("  %-52s  dt=%u  %-18s  off=%12llu  bytes=%12llu\n",
                        te.name.c_str(), te.raw_dtype, shape.c_str(),
                        static_cast<unsigned long long>(te.data_offset),
                        static_cast<unsigned long long>(te.byte_size));
        }
    }

    if (verify_crc) {
        std::printf("\nVerifying CRC32C checksums...\n");
        if (Status st = c.verify_checksums(); !st) {
            std::fprintf(stderr, "[VERIFY FAIL] %s\n", st.message.c_str());
            return 1;
        }
        std::printf("[VERIFY OK] All CRC32C checksums match.\n");
    }

    if (!check_companion.empty()) {
        LoomContainer comp;
        if (Status st = LoomContainer::open_file(check_companion, comp); !st) {
            std::fprintf(stderr, "[COMPANION ERROR] %s\n", st.message.c_str());
            return 1;
        }
        if (Status st = comp.validate_companion(c); !st) {
            std::fprintf(stderr, "[COMPANION MISMATCH] %s\n", st.message.c_str());
            return 1;
        }
        std::printf("\n[COMPANION OK] %s (role=%s, vision_tower=%d, audio_tower=%d, tensors=%zu) matches %s\n",
                    check_companion.c_str(), comp.role().c_str(), comp.is_vision_tower() ? 1 : 0,
                    comp.is_audio_tower() ? 1 : 0, comp.tensor_count(), c.model_uuid_string().c_str());
    }
    return 0;
}
