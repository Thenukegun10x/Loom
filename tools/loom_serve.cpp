#include "loom/chat_template.hpp"
#include "loom/engine.hpp"
#include "loom/json_writer.hpp"
#include "loom/sampler_presets.hpp"
#include "loom/stream_parser.hpp"
#include "io/loom_json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
using SocketFd = SOCKET;
constexpr SocketFd kInvalidSock = INVALID_SOCKET;
inline int close_sock(SocketFd s) { return closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketFd = int;
constexpr SocketFd kInvalidSock = -1;
inline int close_sock(SocketFd s) { return close(s); }
#endif

using namespace loom;
using loom::io_internal::JsonArray;
using loom::io_internal::JsonObject;
using loom::io_internal::JsonParser;
using loom::io_internal::JsonValue;

namespace {

constexpr size_t kMaxHeaderBytes = 64u * 1024u;
constexpr size_t kMaxBodyBytes = 16u * 1024u * 1024u;

int64_t unix_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(std::string_view sv) {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

std::string json_stringify(const JsonValue& val) {
    if (val.is_null()) return "null";
    if (val.is_bool()) return std::get<bool>(val.v) ? "true" : "false";
    if (val.is_number()) {
        double d = std::get<double>(val.v);
        char buf[64];
        if (d == static_cast<double>(static_cast<int64_t>(d)) && std::abs(d) < 1e15) {
            std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(d));
        } else {
            std::snprintf(buf, sizeof(buf), "%.12g", d);
        }
        return buf;
    }
    if (val.is_string()) return json_quote(std::get<std::string>(val.v));
    if (val.is_array()) {
        const auto& arr = std::get<JsonArray>(val.v);
        std::string s = "[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) s.push_back(',');
            s.append(json_stringify(arr[i]));
        }
        s.push_back(']');
        return s;
    }
    const auto& obj = std::get<JsonObject>(val.v);
    std::vector<std::string> keys;
    keys.reserve(obj.size());
    for (const auto& [k, _] : obj) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    std::string s = "{";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) s.push_back(',');
        s.append(json_quote(keys[i]));
        s.push_back(':');
        s.append(json_stringify(obj.at(keys[i])));
    }
    s.push_back('}');
    return s;
}

std::string json_get_str(const JsonValue& obj, const char* key, const std::string& def = "") {
    const JsonValue* v = obj.get(key);
    return (v && v->is_string()) ? std::get<std::string>(v->v) : def;
}

double json_get_num(const JsonValue& obj, const char* key, double def, bool* found = nullptr) {
    const JsonValue* v = obj.get(key);
    if (v && v->is_number()) {
        if (found) *found = true;
        return std::get<double>(v->v);
    }
    if (found) *found = false;
    return def;
}

bool json_get_bool(const JsonValue& obj, const char* key, bool def) {
    const JsonValue* v = obj.get(key);
    return (v && v->is_bool()) ? std::get<bool>(v->v) : def;
}

bool send_all(SocketFd fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        const int sent = send(fd, data + off, static_cast<int>(std::min<size_t>(len - off, 65536u)), 0);
        if (sent <= 0) return false;
        off += static_cast<size_t>(sent);
    }
    return true;
}

bool send_str(SocketFd fd, std::string_view sv) {
    return send_all(fd, sv.data(), sv.size());
}

void send_http_json(SocketFd fd, int code, const char* reason, const std::string& body) {
    std::string hdr =
        "HTTP/1.1 " + std::to_string(code) + " " + reason + "\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    (void)send_str(fd, hdr);
    (void)send_str(fd, body);
}

void send_http_error(SocketFd fd, int code, const char* reason,
                     std::string_view msg, std::string_view type = "invalid_request_error",
                     std::string_view err_code = "", std::string_view param = "") {
    send_http_json(fd, code, reason, json_error_body(msg, type, err_code, param));
}

bool decode_chunked(std::string_view raw, std::string& out) {
    out.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string_view::npos) return false;
        const std::string line = trim(raw.substr(pos, crlf - pos));
        const size_t semi = line.find(';');
        const std::string hex_s = (semi == std::string::npos) ? line : line.substr(0, semi);
        char* endp = nullptr;
        const unsigned long sz = std::strtoul(hex_s.c_str(), &endp, 16);
        if (endp == hex_s.c_str()) return false;
        pos = crlf + 2;
        if (sz == 0) return true;
        if (pos + sz + 2 > raw.size() || out.size() + sz > kMaxBodyBytes) return false;
        out.append(raw.data() + pos, sz);
        pos += sz + 2;
    }
    return false;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

bool read_http_request(SocketFd fd, HttpRequest& req, std::string& err) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        const int r = recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) { err = "client closed"; return false; }
        buf.append(tmp, static_cast<size_t>(r));
        if (buf.size() > kMaxHeaderBytes) { err = "headers too large"; return false; }
    }
    const std::string_view hdr_block(buf.data(), hdr_end);
    size_t line_end = hdr_block.find("\r\n");
    if (line_end == std::string_view::npos) line_end = hdr_block.size();
    {
        std::istringstream ls(std::string(hdr_block.substr(0, line_end)));
        std::string target, version;
        ls >> req.method >> target >> version;
        if (req.method.empty() || target.empty()) { err = "malformed request line"; return false; }
        const size_t q = target.find('?');
        req.path = (q == std::string::npos) ? target : target.substr(0, q);
    }
    size_t p = (line_end < hdr_block.size()) ? line_end + 2 : hdr_block.size();
    while (p < hdr_block.size()) {
        size_t e = hdr_block.find("\r\n", p);
        if (e == std::string_view::npos) e = hdr_block.size();
        const std::string_view line = hdr_block.substr(p, e - p);
        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            req.headers[to_lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
        }
        p = (e < hdr_block.size()) ? e + 2 : hdr_block.size();
    }

    std::string body_raw = buf.substr(hdr_end + 4);
    const auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower(te_it->second).find("chunked") != std::string::npos) {
        while (body_raw.find("\r\n0\r\n\r\n") == std::string::npos && body_raw.rfind("0\r\n\r\n", 0) != 0) {
            const int r = recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) { err = "truncated chunked body"; return false; }
            body_raw.append(tmp, static_cast<size_t>(r));
            if (body_raw.size() > kMaxBodyBytes) { err = "body too large"; return false; }
        }
        if (!decode_chunked(body_raw, req.body)) { err = "invalid chunked encoding"; return false; }
    } else {
        size_t content_len = 0;
        const auto cl_it = req.headers.find("content-length");
        if (cl_it != req.headers.end()) {
            content_len = static_cast<size_t>(std::strtoull(cl_it->second.c_str(), nullptr, 10));
            if (content_len > kMaxBodyBytes) { err = "body too large"; return false; }
        }
        while (body_raw.size() < content_len) {
            const int r = recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) { err = "truncated body"; return false; }
            body_raw.append(tmp, static_cast<size_t>(r));
        }
        req.body = body_raw.substr(0, content_len);
    }
    return true;
}

struct StoredResponse {
    std::string id;
    int64_t created_at = 0;
    std::string model;
    std::string status = "in_progress";
    std::string incomplete_reason;
    std::string error_message;
    std::vector<ChatMessage> conversation; // Full history including generated assistant turn
    std::string response_json;
    std::shared_ptr<std::atomic<bool>> cancel;
    bool store = true;
};

struct RequestStats {
    size_t prompt_tokens = 0;
    size_t cached_tokens = 0;
    size_t prefilled_tokens = 0;
    double prefill_ms = 0.0;
    size_t completion_tokens = 0;
    double decode_ms = 0.0;
    bool used_draft = false;
    int spec_rounds = 0;
    int spec_proposed = 0;
    int spec_accepted = 0;
    double spec_draft_ms = 0.0;
    double spec_markov_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_ctx_ms = 0.0;
    uint64_t prefill_replays = 0;
    uint64_t decode_replays = 0;
    size_t tool_calls = 0;
};

struct AggregateStats {
    uint64_t requests_total = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t cached_tokens_total = 0;
    uint64_t prefilled_tokens_total = 0;
    double prefill_ms_total = 0.0;
    uint64_t completion_tokens_total = 0;
    double decode_ms_total = 0.0;
    uint64_t draft_rounds_total = 0;
    uint64_t draft_proposed_total = 0;
    uint64_t draft_accepted_total = 0;
    uint64_t tool_calls_total = 0;
    std::string last_request_id;
    std::string last_request_stats_json = "null";
};

std::string format_double(double v, int prec = 2) {
    if (!std::isfinite(v)) return "0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return buf;
}

std::string build_loom_stats_json(const RequestStats& st) {
    const double prefill_tok_s = (st.prefill_ms > 0.0) ? (static_cast<double>(st.prefilled_tokens) * 1000.0 / st.prefill_ms) : 0.0;
    const double decode_tok_s = (st.decode_ms > 0.0) ? (static_cast<double>(st.completion_tokens) * 1000.0 / st.decode_ms) : 0.0;
    const double acc_rate = (st.spec_proposed > 0) ? (static_cast<double>(st.spec_accepted) / static_cast<double>(st.spec_proposed)) : 0.0;
    const double acc_per_rnd = (st.spec_rounds > 0) ? (static_cast<double>(st.spec_accepted) / static_cast<double>(st.spec_rounds)) : 0.0;
    const double total_ms = st.prefill_ms + st.decode_ms;

    std::string s = "{\"prompt_tokens\":";
    s.append(std::to_string(st.prompt_tokens));
    s.append(",\"cached_tokens\":");
    s.append(std::to_string(st.cached_tokens));
    s.append(",\"prefilled_tokens\":");
    s.append(std::to_string(st.prefilled_tokens));
    s.append(",\"prefill_ms\":");
    s.append(format_double(st.prefill_ms, 2));
    s.append(",\"prefill_tok_s\":");
    s.append(format_double(prefill_tok_s, 2));
    s.append(",\"completion_tokens\":");
    s.append(std::to_string(st.completion_tokens));
    s.append(",\"decode_ms\":");
    s.append(format_double(st.decode_ms, 2));
    s.append(",\"decode_tok_s\":");
    s.append(format_double(decode_tok_s, 2));
    s.append(",\"total_ms\":");
    s.append(format_double(total_ms, 2));
    s.append(",\"used_draft\":");
    s.append(st.used_draft ? "true" : "false");
    s.append(",\"draft_rounds\":");
    s.append(std::to_string(st.spec_rounds));
    s.append(",\"draft_proposed\":");
    s.append(std::to_string(st.spec_proposed));
    s.append(",\"draft_accepted\":");
    s.append(std::to_string(st.spec_accepted));
    s.append(",\"draft_acceptance_rate\":");
    s.append(format_double(acc_rate, 4));
    s.append(",\"draft_accepted_per_round\":");
    s.append(format_double(acc_per_rnd, 4));
    s.append(",\"draft_ms\":");
    s.append(format_double(st.spec_draft_ms, 2));
    s.append(",\"markov_ms\":");
    s.append(format_double(st.spec_markov_ms, 2));
    s.append(",\"verify_ms\":");
    s.append(format_double(st.spec_verify_ms, 2));
    s.append(",\"ctx_ms\":");
    s.append(format_double(st.spec_ctx_ms, 2));
    s.append(",\"prefill_replays\":");
    s.append(std::to_string(st.prefill_replays));
    s.append(",\"decode_replays\":");
    s.append(std::to_string(st.decode_replays));
    s.append(",\"tool_calls\":");
    s.append(std::to_string(st.tool_calls));
    s.push_back('}');
    return s;
}

struct ServerState {
    std::unique_ptr<LoomEngine> engine;
    std::string model_id;
    std::string api_key;
    bool use_default_sampling = false;
    std::string default_sampling_mode; // "" = off, "auto" = registry lookup, else preset name
    const SamplingPreset* active_sampling_preset = nullptr;
    bool sampling_fallback_used = false;
    SamplerConfig base_sampler_cfg{0.0, 0, 1.0, 0.0, 1.0, 0x4C4F4F4DULL};
    bool has_default_temperature = false;
    bool has_default_top_p = false;
    bool has_default_top_k = false;
    bool has_default_min_p = false;
    bool has_default_repetition_penalty = false;
    double default_temperature = 0.0;
    double default_top_p = 1.0;
    int32_t default_top_k = 0;
    double default_min_p = 0.0;
    double default_repetition_penalty = 1.0;
    int default_max_output_tokens = 512;
    int default_enable_thinking = -1;
    size_t max_stored = 256;

    SamplerConfig resolve_default_sampler(int enable_thinking) const {
        SamplerConfig sc = active_sampling_preset
                               ? select_preset_config(*active_sampling_preset, enable_thinking)
                               : base_sampler_cfg;
        if (has_default_temperature) sc.temperature = default_temperature;
        if (has_default_top_p) sc.top_p = default_top_p;
        if (has_default_top_k) sc.top_k = default_top_k;
        if (has_default_min_p) sc.min_p = default_min_p;
        if (has_default_repetition_penalty) sc.repetition_penalty = default_repetition_penalty;
        return sc;
    }

    std::atomic<uint64_t> next_id{1};
    std::mutex store_mu;
    std::unordered_map<std::string, StoredResponse> store;
    std::deque<std::string> store_order;
    std::mutex stats_mu;
    AggregateStats agg_stats;

    void record_stats(const std::string& resp_id, const RequestStats& st, const std::string& stats_json) {
        std::lock_guard<std::mutex> lock(stats_mu);
        agg_stats.requests_total += 1;
        agg_stats.prompt_tokens_total += st.prompt_tokens;
        agg_stats.cached_tokens_total += st.cached_tokens;
        agg_stats.prefilled_tokens_total += st.prefilled_tokens;
        agg_stats.prefill_ms_total += st.prefill_ms;
        agg_stats.completion_tokens_total += st.completion_tokens;
        agg_stats.decode_ms_total += st.decode_ms;
        agg_stats.draft_rounds_total += static_cast<uint64_t>(st.spec_rounds);
        agg_stats.draft_proposed_total += static_cast<uint64_t>(st.spec_proposed);
        agg_stats.draft_accepted_total += static_cast<uint64_t>(st.spec_accepted);
        agg_stats.tool_calls_total += st.tool_calls;
        agg_stats.last_request_id = resp_id;
        agg_stats.last_request_stats_json = stats_json;
    }

    std::string build_server_stats_json() {
        std::lock_guard<std::mutex> lock(stats_mu);
        const AggregateStats& a = agg_stats;
        const double pf_tok_s = (a.prefill_ms_total > 0.0) ? (static_cast<double>(a.prefilled_tokens_total) * 1000.0 / a.prefill_ms_total) : 0.0;
        const double dc_tok_s = (a.decode_ms_total > 0.0) ? (static_cast<double>(a.completion_tokens_total) * 1000.0 / a.decode_ms_total) : 0.0;
        const double cache_hit_rate = (a.prompt_tokens_total > 0) ? (static_cast<double>(a.cached_tokens_total) / static_cast<double>(a.prompt_tokens_total)) : 0.0;
        const double draft_acc_rate = (a.draft_proposed_total > 0) ? (static_cast<double>(a.draft_accepted_total) / static_cast<double>(a.draft_proposed_total)) : 0.0;
        const double draft_acc_per_rnd = (a.draft_rounds_total > 0) ? (static_cast<double>(a.draft_accepted_total) / static_cast<double>(a.draft_rounds_total)) : 0.0;

        std::string s = "{\"model\":";
        s.append(json_quote(model_id));
        s.append(",\"has_draft\":");
        s.append(engine->has_draft() ? "true" : "false");
        s.append(",\"has_vision\":");
        s.append(engine->has_vision() ? "true" : "false");
        s.append(",\"has_audio\":");
        s.append(engine->has_audio() ? "true" : "false");
        if (!engine->vision_summary().empty()) {
            s.append(",\"vision_summary\":");
            s.append(json_quote(engine->vision_summary()));
        }
        if (!engine->audio_summary().empty()) {
            s.append(",\"audio_summary\":");
            s.append(json_quote(engine->audio_summary()));
        }
        s.append(",\"requests_total\":");
        s.append(std::to_string(a.requests_total));
        s.append(",\"prompt_tokens_total\":");
        s.append(std::to_string(a.prompt_tokens_total));
        s.append(",\"cached_tokens_total\":");
        s.append(std::to_string(a.cached_tokens_total));
        s.append(",\"prefilled_tokens_total\":");
        s.append(std::to_string(a.prefilled_tokens_total));
        s.append(",\"prefix_cache_hit_rate\":");
        s.append(format_double(cache_hit_rate, 4));
        s.append(",\"prefill_ms_total\":");
        s.append(format_double(a.prefill_ms_total, 2));
        s.append(",\"prefill_tok_s\":");
        s.append(format_double(pf_tok_s, 2));
        s.append(",\"completion_tokens_total\":");
        s.append(std::to_string(a.completion_tokens_total));
        s.append(",\"decode_ms_total\":");
        s.append(format_double(a.decode_ms_total, 2));
        s.append(",\"decode_tok_s\":");
        s.append(format_double(dc_tok_s, 2));
        s.append(",\"draft_rounds_total\":");
        s.append(std::to_string(a.draft_rounds_total));
        s.append(",\"draft_proposed_total\":");
        s.append(std::to_string(a.draft_proposed_total));
        s.append(",\"draft_accepted_total\":");
        s.append(std::to_string(a.draft_accepted_total));
        s.append(",\"draft_acceptance_rate\":");
        s.append(format_double(draft_acc_rate, 4));
        s.append(",\"draft_accepted_per_round\":");
        s.append(format_double(draft_acc_per_rnd, 4));
        s.append(",\"tool_calls_total\":");
        s.append(std::to_string(a.tool_calls_total));
        s.append(",\"last_request_id\":");
        s.append(a.last_request_id.empty() ? "null" : json_quote(a.last_request_id));
        s.append(",\"last_request\":");
        s.append(a.last_request_stats_json);
        s.push_back('}');
        return s;
    }

    std::string make_id(const char* prefix) {
        const uint64_t n = next_id.fetch_add(1, std::memory_order_relaxed);
        char buf[48];
        std::snprintf(buf, sizeof(buf), "%s_%012llx", prefix, static_cast<unsigned long long>(n));
        return buf;
    }

    void save_response(StoredResponse rec, bool persist) {
        std::lock_guard<std::mutex> lock(store_mu);
        const std::string rid = rec.id;
        auto it = store.find(rid);
        if (it != store.end()) {
            it->second = std::move(rec);
            return;
        }
        if (!persist) return;
        store.emplace(rid, std::move(rec));
        store_order.push_back(rid);
        while (store_order.size() > max_stored) {
            const std::string& old_id = store_order.front();
            auto oit = store.find(old_id);
            if (oit != store.end() && oit->second.status != "in_progress") {
                store.erase(oit);
                store_order.pop_front();
            } else {
                break;
            }
        }
    }

    void register_inflight(const StoredResponse& rec) {
        std::lock_guard<std::mutex> lock(store_mu);
        store[rec.id] = rec;
        if (rec.store) store_order.push_back(rec.id);
    }

    void finish_inflight(const StoredResponse& rec) {
        std::lock_guard<std::mutex> lock(store_mu);
        if (rec.store) {
            store[rec.id] = rec;
            while (store_order.size() > max_stored) {
                const std::string& old_id = store_order.front();
                auto oit = store.find(old_id);
                if (oit != store.end() && oit->second.status != "in_progress") {
                    store.erase(oit);
                    store_order.pop_front();
                } else {
                    break;
                }
            }
        } else {
            store.erase(rec.id);
        }
    }
};

std::string base64_encode(const uint8_t* data, size_t len) {
    static const char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    for (size_t i = 0; i < len; i += 3u) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           ((i + 1u < len) ? (static_cast<uint32_t>(data[i + 1u]) << 8) : 0u) |
                           ((i + 2u < len) ? static_cast<uint32_t>(data[i + 2u]) : 0u);
        out.push_back(kTab[(v >> 18) & 0x3Fu]);
        out.push_back(kTab[(v >> 12) & 0x3Fu]);
        out.push_back((i + 1u < len) ? kTab[(v >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2u < len) ? kTab[v & 0x3Fu] : '=');
    }
    return out;
}

std::string build_output_items_json(const std::string& reasoning_id, const std::string& reasoning_text,
                                    const std::string& message_id, const std::string& answer_text,
                                    const std::vector<ToolCallItem>& tool_calls,
                                    const std::string& item_status) {
    std::string out = "[";
    bool first = true;
    if (!reasoning_text.empty()) {
        out.append("{\"id\":"); out.append(json_quote(reasoning_id));
        out.append(",\"type\":\"reasoning\",\"status\":"); out.append(json_quote(item_status));
        out.append(",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":");
        out.append(json_quote(reasoning_text));
        out.append("}]}");
        first = false;
    }
    if (!answer_text.empty() || tool_calls.empty()) {
        if (!first) out.push_back(',');
        out.append("{\"id\":"); out.append(json_quote(message_id));
        out.append(",\"type\":\"message\",\"status\":"); out.append(json_quote(item_status));
        out.append(",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
        out.append(json_quote(answer_text));
        out.append(",\"annotations\":[]}]}");
        first = false;
    }
    for (const ToolCallItem& tc : tool_calls) {
        if (!first) out.push_back(',');
        out.append("{\"id\":"); out.append(json_quote("fc_" + tc.call_id));
        out.append(",\"type\":\"function_call\",\"status\":"); out.append(json_quote(item_status));
        out.append(",\"call_id\":"); out.append(json_quote(tc.call_id));
        out.append(",\"name\":"); out.append(json_quote(tc.name));
        out.append(",\"arguments\":"); out.append(json_quote(tc.arguments_json));
        out.append("}");
        first = false;
    }
    out.push_back(']');
    return out;
}

std::string build_response_json(const std::string& resp_id, int64_t created_at,
                                const std::string& model, const std::string& status,
                                const std::string& incomplete_reason,
                                const std::string& error_message,
                                const std::string& output_items_json,
                                const std::string& answer_text,
                                size_t input_tokens, size_t cached_tokens,
                                size_t output_tokens, size_t reasoning_tokens,
                                const std::string& loom_stats_json = "") {
    std::string s = "{\"id\":";
    s.append(json_quote(resp_id));
    s.append(",\"object\":\"response\",\"created_at\":");
    s.append(std::to_string(created_at));
    s.append(",\"status\":");
    s.append(json_quote(status));
    s.append(",\"error\":");
    if (error_message.empty()) {
        s.append("null");
    } else {
        s.append("{\"code\":\"server_error\",\"message\":");
        s.append(json_quote(error_message));
        s.append("}");
    }
    s.append(",\"incomplete_details\":");
    if (incomplete_reason.empty()) {
        s.append("null");
    } else {
        s.append("{\"reason\":");
        s.append(json_quote(incomplete_reason));
        s.append("}");
    }
    s.append(",\"model\":");
    s.append(json_quote(model));
    s.append(",\"output\":");
    s.append(output_items_json);
    s.append(",\"output_text\":");
    s.append(json_quote(answer_text));
    s.append(",\"usage\":{\"input_tokens\":");
    s.append(std::to_string(input_tokens));
    s.append(",\"input_tokens_details\":{\"cached_tokens\":");
    s.append(std::to_string(cached_tokens));
    s.append("},\"output_tokens\":");
    s.append(std::to_string(output_tokens));
    s.append(",\"output_tokens_details\":{\"reasoning_tokens\":");
    s.append(std::to_string(reasoning_tokens));
    s.append("},\"total_tokens\":");
    s.append(std::to_string(input_tokens + output_tokens));
    s.append("}");
    if (!loom_stats_json.empty()) {
        s.append(",\"loom_stats\":");
        s.append(loom_stats_json);
    }
    s.push_back('}');
    return s;
}

bool send_sse(SocketFd fd, const char* event_name, int& seq, const std::string& payload_fields) {
    // payload_fields holds JSON key/value fragments (without outer braces or type/sequence_number).
    std::string data = "{\"type\":";
    data.append(json_quote(event_name));
    data.append(",\"sequence_number\":");
    data.append(std::to_string(seq++));
    if (!payload_fields.empty()) {
        data.push_back(',');
        data.append(payload_fields);
    }
    data.push_back('}');
    std::string frame = "event: ";
    frame.append(event_name);
    frame.append("\ndata: ");
    frame.append(data);
    frame.append("\n\n");
    return send_str(fd, frame);
}

constexpr size_t kMaxImageBytes = 20u * 1024u * 1024u;
constexpr size_t kMaxAudioBytes = 25u * 1024u * 1024u;

int base64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool base64_decode(std::string_view in, size_t max_bytes, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    out.reserve((in.size() / 4u) * 3u);
    int val = 0;
    int valb = -8;
    for (char ch : in) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') break;
        const int d = base64_val(static_cast<unsigned char>(ch));
        if (d < 0) {
            err = "invalid base64 character in media payload";
            return false;
        }
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            if (out.size() >= max_bytes) {
                err = "decoded media payload exceeds size limit";
                return false;
            }
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    if (out.empty()) {
        err = "empty base64 media payload";
        return false;
    }
    return true;
}

bool parse_data_uri(std::string_view uri, std::string& mime_out, std::string& fmt_out,
                    size_t max_bytes, std::vector<uint8_t>& bytes_out, std::string& err) {
    constexpr std::string_view kPrefix = "data:";
    if (uri.rfind(kPrefix, 0) != 0) {
        err = "data URI must start with 'data:'";
        return false;
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        err = "malformed data URI (missing ',')";
        return false;
    }
    const std::string_view meta = uri.substr(kPrefix.size(), comma - kPrefix.size());
    if (meta.find(";base64") == std::string_view::npos) {
        err = "only base64 data URIs are supported";
        return false;
    }
    const size_t semi = meta.find(';');
    mime_out = std::string(meta.substr(0, semi));
    const size_t slash = mime_out.find('/');
    fmt_out = (slash != std::string::npos) ? mime_out.substr(slash + 1) : "";
    return base64_decode(uri.substr(comma + 1), max_bytes, bytes_out, err);
}

bool extract_content_parts(const JsonValue& content_val, std::string& out_text,
                           std::vector<MediaAttachment>& out_media, std::string& err, int& http_status) {
    out_text.clear();
    http_status = 400;
    if (content_val.is_string()) {
        out_text = std::get<std::string>(content_val.v);
        return true;
    }
    if (content_val.is_array()) {
        for (const JsonValue& part : std::get<JsonArray>(content_val.v)) {
            if (part.is_string()) {
                out_text.append(std::get<std::string>(part.v));
                continue;
            }
            if (!part.is_object()) continue;
            const std::string ptype = json_get_str(part, "type", "input_text");
            if (ptype == "input_image" || ptype == "image_url") {
                MediaAttachment att;
                att.kind = MediaKind::Image;
                const JsonValue* iv = part.get("image_url");
                std::string url;
                if (iv && iv->is_string()) {
                    url = std::get<std::string>(iv->v);
                } else if (iv && iv->is_object()) {
                    url = json_get_str(*iv, "url");
                }
                if (url.empty()) {
                    err = "input_image/image_url part is missing a URL or data URI";
                    return false;
                }
                if (url.rfind("data:", 0) == 0) {
                    if (!parse_data_uri(url, att.mime_type, att.format, kMaxImageBytes, att.bytes, err)) {
                        return false;
                    }
                    if (att.mime_type.rfind("image/", 0) != 0) {
                        err = "input_image data URI must have an image/* MIME type (got " + att.mime_type + ")";
                        return false;
                    }
                } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
                    att.url = url;
                } else {
                    err = "input_image image_url must be a base64 data URI or http(s) URL";
                    return false;
                }
                out_media.push_back(std::move(att));
                out_text.append("<|vision_start|><|image|><|vision_end|>");
                continue;
            }
            if (ptype == "input_audio") {
                MediaAttachment att;
                att.kind = MediaKind::Audio;
                const JsonValue* av = part.get("input_audio");
                const JsonValue& src = (av && av->is_object()) ? *av : part;
                const std::string b64 = json_get_str(src, "data");
                att.format = to_lower(json_get_str(src, "format"));
                if (b64.empty()) {
                    err = "input_audio part is missing 'input_audio.data' base64 payload";
                    return false;
                }
                if (att.format.empty()) {
                    err = "input_audio part is missing 'input_audio.format' (expected wav, mp3, flac, ogg, pcm16)";
                    return false;
                }
                if (att.format != "wav" && att.format != "mp3" && att.format != "flac" &&
                    att.format != "ogg" && att.format != "pcm16") {
                    err = "unsupported input_audio format: " + att.format;
                    return false;
                }
                att.mime_type = "audio/" + att.format;
                if (!base64_decode(b64, kMaxAudioBytes, att.bytes, err)) {
                    return false;
                }
                out_media.push_back(std::move(att));
                out_text.append("<|vision_start|><|audio|><|vision_end|>");
                continue;
            }
            const JsonValue* tv = part.get("text");
            if (tv && tv->is_string()) {
                out_text.append(std::get<std::string>(tv->v));
            }
        }
        return true;
    }
    return true;
}

bool extract_content_text(const JsonValue& content_val, std::string& out_text, std::string& err) {
    std::vector<MediaAttachment> unused_media;
    int unused_status = 400;
    return extract_content_parts(content_val, out_text, unused_media, err, unused_status);
}

void parse_json_args_to_params(const std::string& args_json, std::vector<std::pair<std::string, std::string>>& params) {
    params.clear();
    JsonValue v;
    JsonParser p(args_json, 32u);
    if (!p.parse(v) || !v.is_object()) return;
    const auto& obj = std::get<JsonObject>(v.v);
    std::vector<std::string> keys;
    keys.reserve(obj.size());
    for (const auto& [k, _] : obj) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    for (const std::string& k : keys) {
        const JsonValue& val = obj.at(k);
        if (val.is_string()) params.emplace_back(k, std::get<std::string>(val.v));
        else params.emplace_back(k, json_stringify(val));
    }
}

bool check_auth(const HttpRequest& req, const ServerState& st) {
    if (st.api_key.empty()) return true;
    auto it = req.headers.find("authorization");
    if (it == req.headers.end()) return false;
    const std::string expected = "Bearer " + st.api_key;
    return it->second == expected;
}

void handle_create_response(SocketFd fd, const HttpRequest& req, ServerState& state) {
    JsonValue root;
    JsonParser parser(req.body, 32u);
    if (Status st = parser.parse(root); !st || !root.is_object()) {
        send_http_error(fd, 400, "Bad Request", "Invalid JSON body: " + st.message);
        return;
    }

    const std::string req_model = json_get_str(root, "model", state.model_id);
    const std::string instructions = json_get_str(root, "instructions");
    const std::string prev_id = json_get_str(root, "previous_response_id");
    const bool stream = json_get_bool(root, "stream", false);
    const bool store_resp = json_get_bool(root, "store", true);

    std::vector<ChatMessage> messages;
    std::vector<MediaAttachment> request_media;
    bool want_audio_output = false;
    if (const JsonValue* mv = root.get("modalities"); mv && mv->is_array()) {
        for (const JsonValue& m : std::get<JsonArray>(mv->v)) {
            if (m.is_string() && to_lower(std::get<std::string>(m.v)) == "audio") {
                if (!state.engine->has_audio()) {
                    send_http_error(fd, 501, "Not Implemented",
                                    "audio output modality requires --audio <path.aloom>",
                                    "invalid_request_error", "unsupported_modality", "modalities");
                    return;
                }
                want_audio_output = true;
            }
        }
    }
    if (!prev_id.empty()) {
        std::lock_guard<std::mutex> lock(state.store_mu);
        auto it = state.store.find(prev_id);
        if (it == state.store.end()) {
            send_http_error(fd, 404, "Not Found", "previous_response_id not found: " + prev_id,
                            "invalid_request_error", "not_found", "previous_response_id");
            return;
        }
        messages = it->second.conversation;
    }
    if (!instructions.empty()) {
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
            messages[0].content = instructions;
        } else {
            messages.insert(messages.begin(), ChatMessage{"system", instructions, "", {}});
        }
    }

    const JsonValue* input_v = root.get("input");
    if (!input_v) {
        send_http_error(fd, 400, "Bad Request", "Missing required field 'input'",
                        "invalid_request_error", "missing_required_parameter", "input");
        return;
    }
    if (input_v->is_string()) {
        messages.push_back(ChatMessage{"user", std::get<std::string>(input_v->v), "", {}});
    } else if (input_v->is_array()) {
        for (const JsonValue& item : std::get<JsonArray>(input_v->v)) {
            if (!item.is_object()) continue;
            const std::string itype = json_get_str(item, "type", "message");
            if (itype == "function_call") {
                ToolCallItem tc;
                tc.call_id = json_get_str(item, "call_id", "call_0");
                tc.name = json_get_str(item, "name");
                if (const JsonValue* av = item.get("arguments")) {
                    tc.arguments_json = av->is_string() ? std::get<std::string>(av->v) : json_stringify(*av);
                } else {
                    tc.arguments_json = "{}";
                }
                parse_json_args_to_params(tc.arguments_json, tc.params);
                if (!messages.empty() && messages.back().role == "assistant") {
                    messages.back().tool_calls.push_back(std::move(tc));
                } else {
                    messages.push_back(ChatMessage{"assistant", "", "", {std::move(tc)}});
                }
            } else if (itype == "function_call_output") {
                const JsonValue* ov = item.get("output");
                std::string out_s;
                if (ov) {
                    if (ov->is_string()) {
                        out_s = std::get<std::string>(ov->v);
                    } else if (ov->is_array()) {
                        std::string cerr;
                        if (!extract_content_text(*ov, out_s, cerr)) out_s = json_stringify(*ov);
                    } else {
                        out_s = json_stringify(*ov);
                    }
                }
                const std::string cid = json_get_str(item, "call_id");
                const std::string tname = json_get_str(item, "name");
                messages.push_back(ChatMessage{"tool", std::move(out_s), "", {}, cid, tname});
            } else if (itype == "reasoning") {
                // Skip echo of prior reasoning items unless caller folds them via previous_response_id.
                continue;
            } else {
                const std::string role = json_get_str(item, "role", "user");
                const JsonValue* cv = item.get("content");
                std::string txt;
                std::string cerr;
                int cstatus = 400;
                if (cv && !extract_content_parts(*cv, txt, request_media, cerr, cstatus)) {
                    send_http_error(fd, cstatus, cstatus == 501 ? "Not Implemented" : "Bad Request",
                                    cerr, "invalid_request_error", "unsupported_content", "input");
                    return;
                }
                std::vector<ToolCallItem> msg_tcs;
                if (role == "assistant") {
                    if (const JsonValue* tcv = item.get("tool_calls"); tcv && tcv->is_array()) {
                        for (const JsonValue& tc_val : std::get<JsonArray>(tcv->v)) {
                            if (!tc_val.is_object()) continue;
                            const JsonValue* fn_v = tc_val.get("function");
                            const JsonValue& src = (fn_v && fn_v->is_object()) ? *fn_v : tc_val;
                            ToolCallItem tc;
                            tc.call_id = json_get_str(tc_val, "call_id", json_get_str(tc_val, "id", "call_0"));
                            tc.name = json_get_str(src, "name");
                            if (const JsonValue* av = src.get("arguments")) {
                                tc.arguments_json = av->is_string() ? std::get<std::string>(av->v) : json_stringify(*av);
                            } else {
                                tc.arguments_json = "{}";
                            }
                            parse_json_args_to_params(tc.arguments_json, tc.params);
                            if (!tc.name.empty()) msg_tcs.push_back(std::move(tc));
                        }
                    }
                }
                messages.push_back(ChatMessage{role, std::move(txt), "", std::move(msg_tcs)});
            }
        }
    } else {
        send_http_error(fd, 400, "Bad Request", "'input' must be a string or array",
                        "invalid_request_error", "invalid_type", "input");
        return;
    }

    if (!request_media.empty()) {
        bool want_img = false, want_aud = false;
        for (const MediaAttachment& m : request_media) {
            if (m.kind == MediaKind::Image) want_img = true;
            else if (m.kind == MediaKind::Audio) want_aud = true;
        }
        if (want_aud && !state.engine->has_audio()) {
            const std::string msg =
                "parsed " + std::to_string(request_media.size()) +
                " media attachment(s); audio input requires --audio <path.aloom>";
            send_http_error(fd, 501, "Not Implemented", msg, "invalid_request_error", "unsupported_content", "input");
            return;
        }
        if (want_img && !state.engine->has_vision()) {
            const std::string msg =
                "parsed " + std::to_string(request_media.size()) +
                " image attachment(s); image input requires --vision <path.vloom>";
            send_http_error(fd, 501, "Not Implemented", msg, "invalid_request_error", "unsupported_content", "input");
            return;
        }
    }

    // Optional tool definitions.
    std::vector<std::string> tools_json;
    if (const JsonValue* tv = root.get("tools"); tv && tv->is_array()) {
        for (const JsonValue& t : std::get<JsonArray>(tv->v)) {
            tools_json.push_back(json_stringify(t));
        }
    }

    // Optional reasoning effort mapping (default matches MiniCPM5 chat_template.jinja: <think>\n).
    int enable_thinking = state.default_enable_thinking;
    std::string reasoning_effort;
    if (const JsonValue* rv = root.get("reasoning"); rv && rv->is_object()) {
        const std::string eff = to_lower(json_get_str(*rv, "effort"));
        if (eff == "none") {
            enable_thinking = 0;
            reasoning_effort = "low";
        } else if (!eff.empty()) {
            enable_thinking = 1;
            reasoning_effort = eff;
        }
    }
    const ChatTemplateKind chat_kind = detect_chat_template_kind(state.engine->chat_template());
    if (chat_kind == ChatTemplateKind::Muse) {
        if (reasoning_effort == "minimal") reasoning_effort = "low";
        else if (reasoning_effort == "max") reasoning_effort = "xhigh";
        if (reasoning_effort.empty()) {
            if (enable_thinking == 0) reasoning_effort = "low";
            else if (enable_thinking == 1) reasoning_effort = "high";
        }
    }
    const bool lfm3_default_think =
        (chat_kind == ChatTemplateKind::Lfm3) &&
        (state.engine->chat_template().find("enable_thinking | default(false)") == std::string::npos);
    const bool dory2_default_think = (chat_kind == ChatTemplateKind::Dory2);
    if (enable_thinking == -1 && chat_kind != ChatTemplateKind::Zaya &&
        chat_kind != ChatTemplateKind::Lfm2 &&
        chat_kind != ChatTemplateKind::Lfm3 &&
        chat_kind != ChatTemplateKind::Dory2 &&
        state.engine->chat_template().find("<think>") != std::string::npos) {
        enable_thinking = 1;
    }

    // Render chat template & tokenize.
    ChatRenderOptions r_opts;
    r_opts.kind = ChatTemplateKind::Auto;
    r_opts.template_hint = state.engine->chat_template();
    r_opts.tools_json = tools_json;
    r_opts.add_generation_prompt = true;
    r_opts.enable_thinking = enable_thinking;
    r_opts.reasoning_effort = reasoning_effort;
    const std::string prompt_str = render_chat_prompt(messages, r_opts);

    if (!state.engine->has_tokenizer()) {
        send_http_error(fd, 500, "Internal Server Error", "Loaded model has no tokenizer", "server_error");
        return;
    }
    std::vector<int32_t> prompt_ids;
    if (Status st = state.engine->tokenizer().encode(prompt_str, prompt_ids, true); !st) {
        send_http_error(fd, 500, "Internal Server Error", "Tokenization failed: " + st.message, "server_error");
        return;
    }
    const int32_t bos = state.engine->model_config().bos_token_id;
    auto prepend_bos = [&](std::vector<int32_t>& ids) {
        if (bos >= 0 && (ids.empty() || ids[0] != bos)) {
            ids.insert(ids.begin(), bos);
        }
    };
    prepend_bos(prompt_ids);

    // Optional hybrid prefix checkpoint boundaries (system+tools and pre-generation history)
    // so multi-turn chats with history-thinking truncation (Dory2/LFM3/Zaya) still hit KV cache.
    std::vector<size_t> prefix_checkpoints;
    if (chat_kind != ChatTemplateKind::Inkling2 && !messages.empty()) {
        auto add_ckpt_if_prefix = [&](const std::string& pfx_str, size_t min_toks, size_t max_tail) {
            if (pfx_str.empty()) return;
            std::vector<int32_t> pfx_ids;
            if (!state.engine->tokenizer().encode(pfx_str, pfx_ids, true)) return;
            prepend_bos(pfx_ids);
            if (pfx_ids.size() < min_toks || pfx_ids.size() >= prompt_ids.size()) return;
            if (max_tail > 0 && (prompt_ids.size() - pfx_ids.size()) > max_tail) return;
            if (!std::equal(pfx_ids.begin(), pfx_ids.end(), prompt_ids.begin())) return;
            prefix_checkpoints.push_back(pfx_ids.size());
        };
        const bool first_is_sys = (messages[0].role == "system" || messages[0].role == "developer");
        if (first_is_sys || !tools_json.empty()) {
            ChatRenderOptions sys_opts = r_opts;
            sys_opts.add_generation_prompt = false;
            std::vector<ChatMessage> sys_msgs;
            if (first_is_sys) sys_msgs.push_back(messages[0]);
            add_ckpt_if_prefix(render_chat_prompt(sys_msgs, sys_opts), 64u, 0u);
        }
        ChatRenderOptions hist_opts = r_opts;
        hist_opts.add_generation_prompt = false;
        add_ckpt_if_prefix(render_chat_prompt(messages, hist_opts), 32u, 16u);
    }

    const uint32_t max_seq = state.engine->max_seq();
    if (prompt_ids.size() >= max_seq) {
        send_http_error(fd, 400, "Bad Request",
                        "Prompt length (" + std::to_string(prompt_ids.size()) +
                        ") exceeds model max_seq (" + std::to_string(max_seq) + ")",
                        "invalid_request_error", "context_length_exceeded", "input");
        return;
    }

    bool max_tok_explicit = false;
    int32_t max_out = static_cast<int32_t>(json_get_num(root, "max_output_tokens", state.default_max_output_tokens, &max_tok_explicit));
    if (max_out <= 0) {
        send_http_error(fd, 400, "Bad Request", "max_output_tokens must be positive",
                        "invalid_request_error", "invalid_value", "max_output_tokens");
        return;
    }
    const int32_t avail = static_cast<int32_t>(max_seq - prompt_ids.size());
    if (max_out > avail) {
        if (max_tok_explicit) {
            send_http_error(fd, 400, "Bad Request",
                            "prompt_tokens (" + std::to_string(prompt_ids.size()) +
                            ") + max_output_tokens (" + std::to_string(max_out) +
                            ") exceeds max_seq (" + std::to_string(max_seq) + ")",
                            "invalid_request_error", "context_length_exceeded", "max_output_tokens");
            return;
        }
        max_out = avail;
    }

    SamplerConfig sc = state.resolve_default_sampler(enable_thinking);
    sc.temperature = json_get_num(root, "temperature", sc.temperature);
    sc.top_p = json_get_num(root, "top_p", sc.top_p);
    sc.top_k = static_cast<int32_t>(json_get_num(root, "top_k", static_cast<double>(sc.top_k)));
    sc.min_p = json_get_num(root, "min_p", sc.min_p);
    sc.repetition_penalty = json_get_num(root, "repetition_penalty", sc.repetition_penalty);
    bool seed_found = false;
    const double seed_d = json_get_num(root, "seed", 0.0, &seed_found);
    sc.seed = seed_found ? static_cast<uint64_t>(std::llround(seed_d)) : 0x4C4F4F4DULL;

    std::vector<std::string> stops = {"<|im_end|>", "</s>", "<|im_start|>"};
    if (chat_kind == ChatTemplateKind::Inkling2) {
        stops.push_back("<|content_model_end_sampling|>");
        stops.push_back("<|message_user|>");
    }
    if (chat_kind == ChatTemplateKind::Muse) {
        stops.push_back("<|eot|>");
        stops.push_back("<|end_of_text|>");
    }
    if (const JsonValue* sv = root.get("stop")) {
        if (sv->is_string()) stops.push_back(std::get<std::string>(sv->v));
        else if (sv->is_array()) {
            for (const JsonValue& x : std::get<JsonArray>(sv->v)) {
                if (x.is_string()) stops.push_back(std::get<std::string>(x.v));
            }
        }
    }

    const std::string resp_id = state.make_id("resp");
    const std::string rs_id = state.make_id("rs");
    const std::string msg_id = state.make_id("msg");
    const int64_t created_at = unix_now_s();
    auto cancel_flag = std::make_shared<std::atomic<bool>>(false);

    StoredResponse inflight;
    inflight.id = resp_id;
    inflight.created_at = created_at;
    inflight.model = req_model;
    inflight.status = "in_progress";
    inflight.conversation = messages;
    inflight.cancel = cancel_flag;
    inflight.store = store_resp;
    inflight.response_json = build_response_json(resp_id, created_at, req_model, "in_progress", "", "", "[]", "",
                                                 prompt_ids.size(), 0, 0, 0);
    state.register_inflight(inflight);

    int sse_seq = 0;
    bool sock_alive = true;
    if (stream) {
        const std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        sock_alive = send_str(fd, hdr);
        if (sock_alive) {
            const std::string init_json = inflight.response_json;
            sock_alive = send_sse(fd, "response.created", sse_seq, "\"response\":" + init_json) &&
                         send_sse(fd, "response.in_progress", sse_seq, "\"response\":" + init_json);
        }
        if (!sock_alive) cancel_flag->store(true, std::memory_order_relaxed);
    }

    // Preserve special tokens during decode because models like MiniCPM5 register
    // XML tool tags (<function, </function>, <param, </param>, <tool_call>) as
    // special added_tokens; EOS tokens are already filtered via `ev.is_eos` and `stops`.
    Utf8StreamDecoder udec(state.engine->tokenizer(), false);
    StopSequenceFilter stop_filter(stops);
    ThinkStreamSplitter think_split("<think>", "</think>");
    // Match generation prompt state: if prompt ended inside "<think>" (or "<think>\n"), enter Reasoning mode.
    const bool starts_in_reasoning =
        (chat_kind != ChatTemplateKind::Inkling2) &&
        (chat_kind != ChatTemplateKind::Muse) &&
        ((enable_thinking == 1) ||
         (enable_thinking == -1 && (chat_kind == ChatTemplateKind::Zaya || lfm3_default_think || dory2_default_think)));
    if (starts_in_reasoning) {
        std::vector<StreamChunk> dummy;
        think_split.push("<think>", dummy);
    }

    std::string full_reasoning;
    std::string full_raw_text;
    size_t reasoning_tokens = 0;
    bool rs_opened = false;
    bool rs_closed = false;
    bool msg_opened = false;
    bool msg_closed = false;
    int next_out_idx = 0;
    int rs_out_idx = -1;
    int msg_out_idx = -1;
    const bool use_tool_stream_gate = stream && !tools_json.empty();
    bool in_tool_capture = false;
    std::string tool_pending;
    std::string streamed_answer;
    bool stop_seq_matched = false;

    auto close_reasoning_sse = [&]() {
        if (!stream || !rs_opened || rs_closed || !sock_alive) return;
        sock_alive = send_sse(fd, "response.reasoning_text.done", sse_seq,
                              "\"item_id\":" + json_quote(rs_id) +
                              ",\"output_index\":" + std::to_string(rs_out_idx) +
                              ",\"content_index\":0,\"text\":" + json_quote(full_reasoning));
        if (sock_alive) {
            const std::string item_json =
                "{\"id\":" + json_quote(rs_id) +
                ",\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[],"
                "\"content\":[{\"type\":\"reasoning_text\",\"text\":" + json_quote(full_reasoning) + "}]}";
            sock_alive = send_sse(fd, "response.output_item.done", sse_seq,
                                  "\"output_index\":" + std::to_string(rs_out_idx) + ",\"item\":" + item_json);
        }
        rs_closed = true;
    };

    auto open_reasoning_sse = [&]() {
        if (!stream || rs_opened || !sock_alive) return;
        rs_out_idx = next_out_idx++;
        const std::string item_json =
            "{\"id\":" + json_quote(rs_id) +
            ",\"type\":\"reasoning\",\"status\":\"in_progress\",\"summary\":[],\"content\":[]}";
        sock_alive = send_sse(fd, "response.output_item.added", sse_seq,
                              "\"output_index\":" + std::to_string(rs_out_idx) + ",\"item\":" + item_json);
        rs_opened = true;
    };

    auto open_msg_sse = [&]() {
        if (!stream || msg_opened || !sock_alive) return;
        close_reasoning_sse();
        msg_out_idx = next_out_idx++;
        const std::string item_json =
            "{\"id\":" + json_quote(msg_id) +
            ",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}";
        sock_alive = send_sse(fd, "response.output_item.added", sse_seq,
                              "\"output_index\":" + std::to_string(msg_out_idx) + ",\"item\":" + item_json);
        if (sock_alive) {
            sock_alive = send_sse(fd, "response.content_part.added", sse_seq,
                                  "\"item_id\":" + json_quote(msg_id) +
                                  ",\"output_index\":" + std::to_string(msg_out_idx) +
                                  ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}");
        }
        msg_opened = true;
    };

    auto send_msg_delta = [&](std::string_view piece) {
        if (!stream || !sock_alive || piece.empty()) return;
        open_msg_sse();
        if (sock_alive) {
            streamed_answer.append(piece);
            sock_alive = send_sse(fd, "response.output_text.delta", sse_seq,
                                  "\"item_id\":" + json_quote(msg_id) +
                                  ",\"output_index\":" + std::to_string(msg_out_idx) +
                                  ",\"content_index\":0,\"delta\":" + json_quote(piece));
        }
    };

    auto find_tool_tag_start = [](std::string_view s) -> size_t {
        size_t pos = 0;
        while (pos < s.size()) {
            const size_t lt = s.find('<', pos);
            if (lt == std::string_view::npos) return std::string_view::npos;
            if (s.compare(lt, 11, "<tool_call>") == 0) return lt;
            if (s.compare(lt, 18, "<zyphra_tool_call>") == 0) return lt;
            if (s.compare(lt, 19, "<|tool_call_start|>") == 0) return lt;
            if (s.compare(lt, 21, "<atem:function_calls>") == 0) return lt;
            if (s.compare(lt, 13, "<atem:invoke") == 0) return lt;
            if (s.compare(lt, 9, "<function") == 0 && lt + 9 < s.size()) {
                const char c = s[lt + 9];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '/' || c == '>' || c == '=') return lt;
            }
            pos = lt + 1;
        }
        return std::string_view::npos;
    };

    auto tool_tag_hold_len = [](std::string_view s) -> size_t {
        constexpr std::string_view kTags[6] = {
            "<function", "<tool_call>", "<zyphra_tool_call>", "<|tool_call_start|>",
            "<atem:function_calls>", "<atem:invoke"
        };
        size_t hold = 0;
        for (std::string_view tag : kTags) {
            const size_t max_k = std::min(s.size(), tag.size());
            for (size_t k = max_k; k > 0; --k) {
                if (s.compare(s.size() - k, k, tag, 0, k) == 0) {
                    // For wrapper tags an exact match is already handled by find_tool_tag_start;
                    // for "<function" an exact match still waits one char to exclude "<functional".
                    if (tag != "<function" && k == tag.size()) continue;
                    hold = std::max(hold, k);
                    break;
                }
            }
        }
        return hold;
    };

    auto emit_chunks = [&](const std::vector<StreamChunk>& chunks) {
        for (const StreamChunk& ch : chunks) {
            if (ch.text.empty()) continue;
            if (ch.channel == StreamChannel::Reasoning) {
                full_reasoning.append(ch.text);
                if (stream && sock_alive) {
                    open_reasoning_sse();
                    if (sock_alive) {
                        sock_alive = send_sse(fd, "response.reasoning_text.delta", sse_seq,
                                              "\"item_id\":" + json_quote(rs_id) +
                                              ",\"output_index\":" + std::to_string(rs_out_idx) +
                                              ",\"content_index\":0,\"delta\":" + json_quote(ch.text));
                    }
                }
            } else {
                full_raw_text.append(ch.text);
                if (!stream || !sock_alive) continue;
                if (!use_tool_stream_gate) {
                    send_msg_delta(ch.text);
                    continue;
                }
                if (in_tool_capture) continue;
                tool_pending.append(ch.text);
                const size_t cut = find_tool_tag_start(tool_pending);
                if (cut != std::string_view::npos) {
                    const std::string_view pre(tool_pending.data(), cut);
                    if (msg_opened || !trim(pre).empty()) {
                        send_msg_delta(pre);
                    }
                    tool_pending.clear();
                    in_tool_capture = true;
                    continue;
                }
                const size_t hold = tool_tag_hold_len(tool_pending);
                if (tool_pending.size() > hold) {
                    const size_t safe_len = tool_pending.size() - hold;
                    const std::string_view safe(tool_pending.data(), safe_len);
                    // Hold leading whitespace until we know whether normal text or a tool call follows.
                    if (msg_opened || !trim(safe).empty()) {
                        send_msg_delta(safe);
                        tool_pending.erase(0, safe_len);
                    }
                }
            }
        }
    };

    // Muse Glimmer segment router: generated text starts mid-header after the prompt's
    // "<|start|>assistant" anchor: " to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...".
    // Routes to=self to Reasoning, to=commentary/user to Text, and other recipients
    // (tool function/namespace names) to raw tool markup parsed at end of generation.
    enum class MuseSeg { Header, Content };
    MuseSeg muse_seg = MuseSeg::Header;
    std::string muse_buf;
    std::string muse_rec;
    std::string muse_tool_raw;
    auto muse_partial_hold = [](std::string_view s, const std::vector<std::string_view>& tags) -> size_t {
        size_t hold = 0;
        for (std::string_view tag : tags) {
            const size_t max_k = std::min(s.size(), tag.size() - 1);
            for (size_t k = max_k; k > 0; --k) {
                if (s.compare(s.size() - k, k, tag, 0, k) == 0) {
                    hold = std::max(hold, k);
                    break;
                }
            }
        }
        return hold;
    };
    const std::vector<std::string_view> muse_ctrl_tags = {
        "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"
    };
    auto route_muse = [&](std::string_view piece, bool flush_all, std::vector<StreamChunk>& out) {
        muse_buf.append(piece);
        auto append_seg = [&](std::string_view seg) {
            if (seg.empty()) return;
            if (muse_seg == MuseSeg::Content && muse_rec == "self") {
                out.push_back(StreamChunk{StreamChannel::Reasoning, std::string(seg)});
            } else if (muse_seg == MuseSeg::Content &&
                       (muse_rec.empty() || muse_rec == "user" || muse_rec == "commentary")) {
                out.push_back(StreamChunk{StreamChannel::Text, std::string(seg)});
            } else {
                muse_tool_raw.append(seg.data(), seg.size());
            }
        };
        while (!muse_buf.empty()) {
            if (muse_seg == MuseSeg::Header) {
                const size_t mp = muse_buf.find("<|message|>");
                if (mp != std::string::npos) {
                    std::string_view hdr(muse_buf.data(), mp);
                    std::string rec = "user";
                    size_t tp = hdr.rfind("to=");
                    if (tp != std::string_view::npos) {
                        auto is_ws = [](char c) {
                            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
                        };
                        size_t a = tp + 3;
                        while (a < hdr.size() && is_ws(hdr[a])) ++a;
                        size_t b = a;
                        while (b < hdr.size() && !is_ws(hdr[b]) && hdr[b] != '<' && hdr[b] != '>') ++b;
                        if (b > a) rec.assign(hdr.substr(a, b - a));
                    }
                    muse_rec = std::move(rec);
                    muse_buf.erase(0, mp + std::string_view("<|message|>").size());
                    muse_seg = MuseSeg::Content;
                    continue;
                }
                // Consume stray terminators in header (e.g. an empty segment).
                size_t term_pos = std::string::npos;
                size_t term_len = 0;
                for (std::string_view tag : {"<|eom|>", "<|eot|>", "<|end_of_text|>"}) {
                    const size_t p = muse_buf.find(tag);
                    if (p < term_pos) { term_pos = p; term_len = tag.size(); }
                }
                if (term_pos != std::string::npos) {
                    muse_buf.erase(0, term_pos + term_len);
                    continue;
                }
                if (flush_all) {
                    const std::string_view rem(muse_buf);
                    if (!trim(rem).empty() && rem.find("<|start|>") == std::string_view::npos &&
                        rem.find("assistant") == std::string_view::npos) {
                        out.push_back(StreamChunk{StreamChannel::Text, std::string(rem)});
                    }
                    muse_buf.clear();
                }
                break;
            }
            size_t best = std::string::npos;
            size_t best_len = 0;
            for (std::string_view tag : {"<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"}) {
                const size_t p = muse_buf.find(tag);
                if (p < best) { best = p; best_len = tag.size(); }
            }
            if (best != std::string::npos) {
                append_seg(std::string_view(muse_buf.data(), best));
                muse_buf.erase(0, best + best_len);
                muse_seg = MuseSeg::Header;
                continue;
            }
            const size_t hold = flush_all ? 0u : muse_partial_hold(muse_buf, muse_ctrl_tags);
            if (muse_buf.size() > hold) {
                const size_t safe_len = muse_buf.size() - hold;
                append_seg(std::string_view(muse_buf.data(), safe_len));
                muse_buf.erase(0, safe_len);
            }
            break;
        }
    };

    if (want_audio_output) {
        GenerateAudioResult ares;
        const int max_frames = std::max(1, std::min(max_out, 250));
        if (Status ast = state.engine->generate_audio(prompt_ids, max_frames, ares); !ast) {
            send_http_error(fd, 500, "Internal Server Error", ast.message, "server_error", "audio_failed", "");
            return;
        }
        const std::string wav_b64 = base64_encode(ares.wav_bytes.data(), ares.wav_bytes.size());
        const std::string resp_id = state.make_id("resp");
        std::string body;
        body.append("{\"id\":"); body.append(json_quote(resp_id));
        body.append(",\"object\":\"response\",\"status\":\"completed\",\"model\":");
        body.append(json_quote(req_model));
        body.append(",\"output\":[{\"type\":\"output_audio\",\"format\":\"wav\",\"sample_rate\":");
        body.append(std::to_string(ares.sample_rate));
        body.append(",\"data\":"); body.append(json_quote(wav_b64));
        body.append("}],\"loom_audio_stats\":{\"frames\":");
        body.append(std::to_string(ares.num_frames));
        body.append(",\"prefill_ms\":"); body.append(std::to_string(ares.prefill_ms));
        body.append(",\"decode_ms\":"); body.append(std::to_string(ares.decode_ms));
        body.append(",\"codec_ms\":"); body.append(std::to_string(ares.codec_ms));
        body.append("}}");
        send_http_json(fd, 200, "OK", body);
        return;
    }

    // Inkling-2 segment router: splits <|message_model|><|content_thinking|> /
    // <|content_text|> / NAME<|content_invoke_tool_json|> ... <|end_message|>.
    enum class InklingSeg { WaitTag, Thinking, Text, Tool };
    InklingSeg ink_seg = InklingSeg::WaitTag;
    std::string ink_buf;
    auto inkling_hold_len = [](std::string_view s) -> size_t {
        constexpr std::string_view kCtrl[] = {
            "<|message_model|>", "<|content_thinking|>", "<|content_text|>",
            "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>"
        };
        size_t hold = 0;
        for (std::string_view tag : kCtrl) {
            const size_t max_k = std::min(s.size(), tag.size() - 1);
            for (size_t k = max_k; k > 0; --k) {
                if (s.compare(s.size() - k, k, tag, 0, k) == 0) {
                    hold = std::max(hold, k);
                    break;
                }
            }
        }
        return hold;
    };
    auto route_inkling = [&](std::string_view piece, bool flush_all, std::vector<StreamChunk>& out) {
        ink_buf.append(piece);
        while (!ink_buf.empty()) {
            if (ink_seg == InklingSeg::WaitTag) {
                const size_t mm = ink_buf.find("<|message_model|>");
                const size_t ct = ink_buf.find("<|content_thinking|>");
                const size_t cx = ink_buf.find("<|content_text|>");
                const size_t ci = ink_buf.find("<|content_invoke_tool_json|>");
                const size_t es = ink_buf.find("<|content_model_end_sampling|>");
                const size_t em = ink_buf.find("<|end_message|>");
                size_t best = std::string::npos;
                int which = -1;
                auto upd = [&](size_t p, int w) { if (p < best) { best = p; which = w; } };
                upd(ct, 1); upd(cx, 2); upd(ci, 3); upd(es, 4); upd(em, 5);
                if (best != std::string::npos) {
                    if (which == 3) {
                        const size_t hdr = (mm != std::string::npos && mm < best) ? mm : best;
                        full_raw_text.append(ink_buf.data() + hdr, best - hdr);
                        full_raw_text.append("<|content_invoke_tool_json|>");
                        ink_buf.erase(0, best + std::string_view("<|content_invoke_tool_json|>").size());
                        ink_seg = InklingSeg::Tool;
                    } else if (which == 1) {
                        ink_buf.erase(0, best + std::string_view("<|content_thinking|>").size());
                        ink_seg = InklingSeg::Thinking;
                    } else if (which == 2) {
                        ink_buf.erase(0, best + std::string_view("<|content_text|>").size());
                        ink_seg = InklingSeg::Text;
                    } else if (which == 4) {
                        ink_buf.erase(0, best + std::string_view("<|content_model_end_sampling|>").size());
                    } else {
                        ink_buf.erase(0, best + std::string_view("<|end_message|>").size());
                    }
                    continue;
                }
                if (flush_all) {
                    const std::string_view rem(ink_buf);
                    if (mm == std::string::npos && !trim(rem).empty()) {
                        out.push_back(StreamChunk{StreamChannel::Text, std::string(rem)});
                    }
                    ink_buf.clear();
                }
                break;
            }
            const size_t em = ink_buf.find("<|end_message|>");
            if (em != std::string::npos) {
                const std::string_view seg_txt(ink_buf.data(), em);
                if (ink_seg == InklingSeg::Thinking) {
                    if (!seg_txt.empty()) out.push_back(StreamChunk{StreamChannel::Reasoning, std::string(seg_txt)});
                } else if (ink_seg == InklingSeg::Text) {
                    if (!seg_txt.empty()) out.push_back(StreamChunk{StreamChannel::Text, std::string(seg_txt)});
                } else if (ink_seg == InklingSeg::Tool) {
                    full_raw_text.append(seg_txt);
                    full_raw_text.append("<|end_message|>");
                }
                ink_buf.erase(0, em + std::string_view("<|end_message|>").size());
                ink_seg = InklingSeg::WaitTag;
                continue;
            }
            const size_t hold = flush_all ? 0 : inkling_hold_len(ink_buf);
            if (ink_buf.size() > hold) {
                const size_t safe_len = ink_buf.size() - hold;
                const std::string_view seg_txt(ink_buf.data(), safe_len);
                if (ink_seg == InklingSeg::Thinking) {
                    out.push_back(StreamChunk{StreamChannel::Reasoning, std::string(seg_txt)});
                } else if (ink_seg == InklingSeg::Text) {
                    out.push_back(StreamChunk{StreamChannel::Text, std::string(seg_txt)});
                } else if (ink_seg == InklingSeg::Tool) {
                    full_raw_text.append(seg_txt);
                }
                ink_buf.erase(0, safe_len);
            }
            break;
        }
    };

    GenerateRequest greq;
    greq.prompt_ids = prompt_ids;
    greq.media = std::move(request_media);
    greq.max_new_tokens = max_out;
    greq.sampler = sc;
    greq.draft_mode = DraftMode::Auto;
    greq.reuse_prefix = true;
    greq.prefix_checkpoints = std::move(prefix_checkpoints);
    greq.cancel = cancel_flag.get();
    greq.on_token = [&](const TokenEvent& ev) -> bool {
        if (ev.is_eos) return true; // Let engine stop cleanly on EOS.
        const std::string delta = udec.push(ev.token_id);
        std::string safe;
        const bool hit_stop = stop_filter.push(delta, safe);
        if (!safe.empty()) {
            std::vector<StreamChunk> chunks;
            if (chat_kind == ChatTemplateKind::Inkling2 || chat_kind == ChatTemplateKind::Muse) {
                if (chat_kind == ChatTemplateKind::Inkling2) route_inkling(safe, false, chunks);
                else route_muse(safe, false, chunks);
                for (const auto& c : chunks) {
                    if (c.channel == StreamChannel::Reasoning) ++reasoning_tokens;
                }
            } else {
                const bool was_rs = think_split.in_reasoning();
                think_split.push(safe, chunks);
                if (was_rs || think_split.in_reasoning()) ++reasoning_tokens;
            }
            emit_chunks(chunks);
        }
        if (hit_stop) {
            stop_seq_matched = true;
            return false;
        }
        if (stream && !sock_alive) {
            cancel_flag->store(true, std::memory_order_relaxed);
            return false;
        }
        return true;
    };

    GenerateResult gres;
    const Status gen_st = state.engine->generate(greq, gres);

    // Flush trailing decoders/filters.
    {
        std::string tail = udec.flush();
        std::string safe;
        if (!stop_seq_matched) {
            stop_seq_matched = stop_filter.push(tail, safe);
            if (!stop_seq_matched) stop_filter.flush(safe);
        }
        std::vector<StreamChunk> chunks;
        if (chat_kind == ChatTemplateKind::Inkling2 || chat_kind == ChatTemplateKind::Muse) {
            if (chat_kind == ChatTemplateKind::Inkling2) route_inkling(safe, true, chunks);
            else route_muse(safe, true, chunks);
        } else {
            if (!safe.empty()) think_split.push(safe, chunks);
            think_split.flush(chunks);
        }
        emit_chunks(chunks);
    }

    // Extract optional tool calls cleanly from assistant text using tool schemas.
    std::string final_answer = full_raw_text;
    std::vector<ToolCallItem> tool_calls;
    if (!tools_json.empty()) {
        std::string cleaned;
        if (chat_kind == ChatTemplateKind::Muse) {
            std::string muse_source = full_raw_text;
            muse_source.append(muse_tool_raw);
            parse_muse_tool_calls(muse_source, tools_json, cleaned, tool_calls);
        } else if (chat_kind == ChatTemplateKind::Inkling2 ||
                   full_raw_text.find("<|content_invoke_tool_json|>") != std::string::npos) {
            parse_inkling2_tool_calls(full_raw_text, tools_json, cleaned, tool_calls);
        }
        if (tool_calls.empty() && chat_kind != ChatTemplateKind::Muse &&
            full_raw_text.find("<|tool_call_start|>") != std::string::npos) {
            parse_lfm2_tool_calls(full_raw_text, tools_json, cleaned, tool_calls);
        }
        if (tool_calls.empty() && chat_kind != ChatTemplateKind::Muse) {
            parse_xml_tool_calls(full_raw_text, tools_json, cleaned, tool_calls);
        }
        final_answer = std::move(cleaned);
        if (!tool_calls.empty() && trim(final_answer).empty()) {
            final_answer.clear();
        }
    }

    std::string final_status = "completed";
    std::string incomplete_reason;
    std::string err_msg;
    if (!gen_st) {
        final_status = "failed";
        err_msg = gen_st.message;
    } else if (stop_seq_matched || gres.finish_reason == FinishReason::Stop) {
        final_status = "completed";
    } else if (gres.finish_reason == FinishReason::Length) {
        final_status = "incomplete";
        incomplete_reason = "max_output_tokens";
    } else {
        final_status = "cancelled";
    }

    const size_t prompt_tok_eff = gres.prompt_tokens > 0 ? gres.prompt_tokens : prompt_ids.size();
    RequestStats rstats;
    rstats.prompt_tokens = prompt_tok_eff;
    rstats.cached_tokens = std::min(gres.cached_tokens, prompt_tok_eff);
    rstats.prefilled_tokens = prompt_tok_eff - rstats.cached_tokens;
    rstats.prefill_ms = gres.prefill_ms;
    rstats.completion_tokens = gres.completion_tokens;
    rstats.decode_ms = gres.decode_ms;
    rstats.used_draft = gres.used_draft;
    if (rstats.used_draft) {
        rstats.spec_rounds = gres.spec_rounds;
        rstats.spec_proposed = gres.spec_proposed;
        rstats.spec_accepted = gres.spec_accepted;
    }
    rstats.spec_draft_ms = gres.spec_draft_ms;
    rstats.spec_markov_ms = gres.spec_markov_ms;
    rstats.spec_verify_ms = gres.spec_verify_ms;
    rstats.spec_ctx_ms = gres.spec_ctx_ms;
    rstats.prefill_replays = gres.prefill_replays;
    rstats.decode_replays = gres.decode_replays;
    rstats.tool_calls = tool_calls.size();
    const std::string stats_json = build_loom_stats_json(rstats);
    state.record_stats(resp_id, rstats, stats_json);

    {
        const double pf_tps = rstats.prefill_ms > 0.0 ? (static_cast<double>(rstats.prefilled_tokens) * 1000.0 / rstats.prefill_ms) : 0.0;
        const double dc_tps = rstats.decode_ms > 0.0 ? (static_cast<double>(rstats.completion_tokens) * 1000.0 / rstats.decode_ms) : 0.0;
        const bool draft_active = rstats.used_draft;
        const int draft_accepted = draft_active ? rstats.spec_accepted : 0;
        const int draft_proposed = draft_active ? rstats.spec_proposed : 0;
        const int draft_rounds = draft_active ? rstats.spec_rounds : 0;
        const double acc_pct = draft_proposed > 0 ? (100.0 * static_cast<double>(draft_accepted) / static_cast<double>(draft_proposed)) : 0.0;
        const double acc_rnd = draft_rounds > 0 ? (static_cast<double>(draft_accepted) / static_cast<double>(draft_rounds)) : 0.0;
        std::fprintf(stderr,
                     "[loom_serve] %s status=%s in=%zu cached=%zu pf=%zu (%.1fms, %.1f tok/s) "
                     "out=%zu (%.1fms, %.1f tok/s) draft=%d/%d (%.1f%%, %.2f acc/rnd, %d rnd) tools=%zu\n",
                     resp_id.c_str(), final_status.c_str(),
                     rstats.prompt_tokens, rstats.cached_tokens, rstats.prefilled_tokens,
                     rstats.prefill_ms, pf_tps,
                     rstats.completion_tokens, rstats.decode_ms, dc_tps,
                     draft_accepted, draft_proposed, acc_pct, acc_rnd, draft_rounds,
                     rstats.tool_calls);
        std::fflush(stderr);
    }

    const std::string output_items_json =
        build_output_items_json(rs_id, full_reasoning, msg_id, final_answer, tool_calls, final_status);
    const std::string resp_json =
        build_response_json(resp_id, created_at, req_model, final_status, incomplete_reason, err_msg,
                            output_items_json, final_answer,
                            prompt_tok_eff, rstats.cached_tokens, gres.completion_tokens, reasoning_tokens,
                            stats_json);

    inflight.status = final_status;
    inflight.incomplete_reason = incomplete_reason;
    inflight.error_message = err_msg;
    inflight.response_json = resp_json;
    inflight.conversation.push_back(ChatMessage{"assistant", final_answer, full_reasoning, tool_calls});
    state.finish_inflight(inflight);

    if (!stream) {
        if (!gen_st) {
            send_http_error(fd, 500, "Internal Server Error", gen_st.message, "server_error");
        } else {
            send_http_json(fd, 200, "OK", resp_json);
        }
        return;
    }

    if (sock_alive) {
        close_reasoning_sse();
        if (use_tool_stream_gate) {
            std::string rem;
            if (final_answer.rfind(streamed_answer, 0) == 0) {
                rem = final_answer.substr(streamed_answer.size());
            } else if (!msg_opened) {
                rem = final_answer;
            }
            if (!rem.empty() && (msg_opened || !trim(rem).empty() || tool_calls.empty())) {
                send_msg_delta(rem);
            } else if (!msg_opened && tool_calls.empty()) {
                open_msg_sse();
            }
        } else if (!msg_opened && tool_calls.empty()) {
            open_msg_sse();
        }
        if (msg_opened && !msg_closed && sock_alive) {
            sock_alive = send_sse(fd, "response.output_text.done", sse_seq,
                                  "\"item_id\":" + json_quote(msg_id) +
                                  ",\"output_index\":" + std::to_string(msg_out_idx) +
                                  ",\"content_index\":0,\"text\":" + json_quote(final_answer));
            if (sock_alive) {
                sock_alive = send_sse(fd, "response.content_part.done", sse_seq,
                                      "\"item_id\":" + json_quote(msg_id) +
                                      ",\"output_index\":" + std::to_string(msg_out_idx) +
                                      ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":" +
                                      json_quote(final_answer) + ",\"annotations\":[]}");
            }
            if (sock_alive) {
                const std::string item_json =
                    "{\"id\":" + json_quote(msg_id) +
                    ",\"type\":\"message\",\"status\":" + json_quote(final_status) +
                    ",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":" +
                    json_quote(final_answer) + ",\"annotations\":[]}]}";
                sock_alive = send_sse(fd, "response.output_item.done", sse_seq,
                                      "\"output_index\":" + std::to_string(msg_out_idx) + ",\"item\":" + item_json);
            }
            msg_closed = true;
        }
        for (const ToolCallItem& tc : tool_calls) {
            if (!sock_alive) break;
            const int oi = next_out_idx++;
            const std::string fc_id = "fc_" + tc.call_id;
            const std::string item_init_json =
                "{\"id\":" + json_quote(fc_id) +
                ",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":" + json_quote(tc.call_id) +
                ",\"name\":" + json_quote(tc.name) + ",\"arguments\":\"\"}";
            const std::string item_done_json =
                "{\"id\":" + json_quote(fc_id) +
                ",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":" + json_quote(tc.call_id) +
                ",\"name\":" + json_quote(tc.name) + ",\"arguments\":" + json_quote(tc.arguments_json) + "}";
            sock_alive = send_sse(fd, "response.output_item.added", sse_seq,
                                  "\"output_index\":" + std::to_string(oi) + ",\"item\":" + item_init_json) &&
                         send_sse(fd, "response.function_call_arguments.delta", sse_seq,
                                  "\"item_id\":" + json_quote(fc_id) +
                                  ",\"output_index\":" + std::to_string(oi) +
                                  ",\"delta\":" + json_quote(tc.arguments_json)) &&
                         send_sse(fd, "response.function_call_arguments.done", sse_seq,
                                  "\"item_id\":" + json_quote(fc_id) +
                                  ",\"output_index\":" + std::to_string(oi) +
                                  ",\"name\":" + json_quote(tc.name) +
                                  ",\"arguments\":" + json_quote(tc.arguments_json)) &&
                         send_sse(fd, "response.output_item.done", sse_seq,
                                  "\"output_index\":" + std::to_string(oi) + ",\"item\":" + item_done_json);
        }
        if (sock_alive) {
            const char* term_ev = (final_status == "completed") ? "response.completed"
                                : (final_status == "incomplete") ? "response.incomplete"
                                : "response.failed";
            (void)send_sse(fd, term_ev, sse_seq, "\"response\":" + resp_json);
        }
    }
}

void handle_connection(SocketFd fd, ServerState& state) {
    HttpRequest req;
    std::string err;
    if (!read_http_request(fd, req, err)) {
        close_sock(fd);
        return;
    }

    if (req.method == "OPTIONS") {
        const std::string hdr =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
            "Connection: close\r\n\r\n";
        (void)send_str(fd, hdr);
        close_sock(fd);
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        const std::string preset_name = state.active_sampling_preset
                                            ? std::string(state.active_sampling_preset->name)
                                            : (state.sampling_fallback_used ? "fallback" : "");
        const std::string body =
            "{\"status\":\"ok\",\"model\":" + json_quote(state.model_id) +
            ",\"device\":" + json_quote(state.engine->device_name()) +
            ",\"arch\":" + json_quote(state.engine->device_arch()) +
            ",\"max_seq\":" + std::to_string(state.engine->max_seq()) +
            ",\"has_draft\":" + (state.engine->has_draft() ? "true" : "false") +
            ",\"sampling_preset\":" + (preset_name.empty() ? "null" : json_quote(preset_name)) +
            ",\"sampling_fallback\":" + (state.sampling_fallback_used ? "true" : "false") + "}";
        send_http_json(fd, 200, "OK", body);
        close_sock(fd);
        return;
    }

    if (!check_auth(req, state)) {
        send_http_error(fd, 401, "Unauthorized", "Invalid or missing API key", "authentication_error", "invalid_api_key");
        close_sock(fd);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        const std::string body =
            "{\"object\":\"list\",\"data\":[{\"id\":" + json_quote(state.model_id) +
            ",\"object\":\"model\",\"owned_by\":\"loom\",\"capabilities\":{\"vision\":" +
            (state.engine->has_vision() ? "true" : "false") +
            ",\"audio\":" + (state.engine->has_audio() ? "true" : "false") + "}}]}";
        send_http_json(fd, 200, "OK", body);
        close_sock(fd);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/stats") {
        send_http_json(fd, 200, "OK", state.build_server_stats_json());
        close_sock(fd);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/responses") {
        handle_create_response(fd, req, state);
        close_sock(fd);
        return;
    }

    constexpr std::string_view kRespPrefix = "/v1/responses/";
    if (req.path.rfind(kRespPrefix, 0) == 0) {
        const std::string rest = req.path.substr(kRespPrefix.size());
        constexpr std::string_view kCancelSuffix = "/cancel";
        if (req.method == "POST" && rest.size() > kCancelSuffix.size() &&
            rest.compare(rest.size() - kCancelSuffix.size(), kCancelSuffix.size(), kCancelSuffix) == 0) {
            const std::string rid = rest.substr(0, rest.size() - kCancelSuffix.size());
            std::string body;
            bool found = false;
            {
                std::lock_guard<std::mutex> lock(state.store_mu);
                auto it = state.store.find(rid);
                if (it != state.store.end()) {
                    found = true;
                    if (it->second.cancel) it->second.cancel->store(true, std::memory_order_relaxed);
                    body = it->second.response_json;
                }
            }
            if (!found) send_http_error(fd, 404, "Not Found", "Response not found: " + rid, "invalid_request_error", "not_found");
            else send_http_json(fd, 200, "OK", body);
            close_sock(fd);
            return;
        }
        if (req.method == "GET") {
            std::string body;
            bool found = false;
            {
                std::lock_guard<std::mutex> lock(state.store_mu);
                auto it = state.store.find(rest);
                if (it != state.store.end()) { found = true; body = it->second.response_json; }
            }
            if (!found) send_http_error(fd, 404, "Not Found", "Response not found: " + rest, "invalid_request_error", "not_found");
            else send_http_json(fd, 200, "OK", body);
            close_sock(fd);
            return;
        }
        if (req.method == "DELETE") {
            bool erased = false;
            {
                std::lock_guard<std::mutex> lock(state.store_mu);
                erased = state.store.erase(rest) > 0;
            }
            if (!erased) send_http_error(fd, 404, "Not Found", "Response not found: " + rest, "invalid_request_error", "not_found");
            else send_http_json(fd, 200, "OK", "{\"id\":" + json_quote(rest) + ",\"object\":\"response.deleted\",\"deleted\":true}");
            close_sock(fd);
            return;
        }
    }

    send_http_error(fd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path, "invalid_request_error", "not_found");
    close_sock(fd);
}

} // namespace

int main(int argc, char** argv) {
    EngineConfig ecfg;
    std::string host = "127.0.0.1";
    int port = 8000;
    ServerState state;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) ecfg.model_path = argv[++i];
        else if (a == "--draft" && i + 1 < argc) ecfg.draft_model_path = argv[++i];
        else if (a == "--vision" && i + 1 < argc) ecfg.vision_path = argv[++i];
        else if (a == "--audio" && i + 1 < argc) ecfg.audio_path = argv[++i];
        else if (a == "--kv-dtype" && i + 1 < argc) ecfg.kv_dtype = argv[++i];
        else if (a == "--loops" && i + 1 < argc) {
            const int lv = std::atoi(argv[++i]);
            if (lv < 1 || lv > 8) {
                std::fprintf(stderr, "invalid --loops %d (expected 1..8)\n", lv);
                return 2;
            }
            ecfg.loops = lv;
        }
        else if (a == "--draft-loops" && i + 1 < argc) {
            const int lv = std::atoi(argv[++i]);
            if (lv < 1 || lv > 7) {
                std::fprintf(stderr, "invalid --draft-loops %d (expected 1..7)\n", lv);
                return 2;
            }
            ecfg.draft_loops = lv;
        }
        else if (a == "--last-loop") ecfg.last_loop = true;
        else if (a == "--expert-cache-gb" && i + 1 < argc) ecfg.expert_cache_gb = std::strtod(argv[++i], nullptr);
        else if (a == "--les-k" && i + 1 < argc) {
            const std::string v = argv[++i];
            ecfg.les_k = (v == "auto") ? -1 : static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10));
        }
        else if (a == "--les-max-copy" && i + 1 < argc) ecfg.les_max_copy = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--gpu-paging" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "auto") ecfg.gpu_paging = -1;
            else if (v == "off" || v == "0") ecfg.gpu_paging = 0;
            else if (v == "on" || v == "1") ecfg.gpu_paging = 1;
            else { std::fprintf(stderr, "invalid --gpu-paging value: %s (expected auto|on|off)\n", v.c_str()); return 1; }
        }
        else if (a == "--offload-embeddings") ecfg.offload_embeddings = true;
        else if (a == "--max-seq" && i + 1 < argc) ecfg.max_seq = std::max<uint32_t>(64, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        else if (a == "--chunk-size" && i + 1 < argc) ecfg.chunk_size = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--draft-window" && i + 1 < argc) ecfg.draft_window = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--draft-cap" && i + 1 < argc) ecfg.draft_cap = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--model-id" && i + 1 < argc) state.model_id = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) state.api_key = argv[++i];
        else if (a == "--default-sampling") {
            state.use_default_sampling = true;
            if (i + 1 < argc && std::string_view(argv[i + 1]).rfind("--", 0) != 0) {
                state.default_sampling_mode = argv[++i];
            } else {
                state.default_sampling_mode = "auto";
            }
        }
        else if (a == "--default-temperature" && i + 1 < argc) {
            state.default_temperature = std::strtod(argv[++i], nullptr);
            state.has_default_temperature = true;
        }
        else if (a == "--default-top-p" && i + 1 < argc) {
            state.default_top_p = std::strtod(argv[++i], nullptr);
            state.has_default_top_p = true;
        }
        else if (a == "--default-top-k" && i + 1 < argc) {
            state.default_top_k = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
            state.has_default_top_k = true;
        }
        else if (a == "--default-min-p" && i + 1 < argc) {
            state.default_min_p = std::strtod(argv[++i], nullptr);
            state.has_default_min_p = true;
        }
        else if (a == "--default-repetition-penalty" && i + 1 < argc) {
            state.default_repetition_penalty = std::strtod(argv[++i], nullptr);
            state.has_default_repetition_penalty = true;
        }
        else if (a == "--default-max-tokens" && i + 1 < argc) state.default_max_output_tokens = std::max(1, std::atoi(argv[++i]));
        else if (a == "--max-stored" && i + 1 < argc) state.max_stored = static_cast<size_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--enable-thinking") state.default_enable_thinking = 1;
        else if (a == "--no-thinking") state.default_enable_thinking = 0;
        else if (a == "--version") {
            std::printf("loom_serve %s\n", LOOM_VERSION_STRING);
            return 0;
        }
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: loom_serve --model <path> [--draft <path>] [--vision <path.vloom>] [--audio <path.aloom>] [--host 127.0.0.1] [--port 8000] "
                        "[--model-id name] [--kv-dtype bf16|int8] [--loops n] [--draft-loops n] [--last-loop] [--expert-cache-gb gb] [--les-k auto|0|n] [--les-max-copy n] [--gpu-paging auto|on|off] [--offload-embeddings] [--max-seq 4096] [--chunk-size 1024] "
                        "[--api-key key] [--default-sampling [auto|preset]] [--default-temperature 0.0] "
                        "[--default-top-p 1.0] [--default-top-k 0] [--default-min-p 0.0] "
                        "[--default-repetition-penalty 1.0] [--enable-thinking|--no-thinking]\n"
                        "Sampling presets:");
            for (const SamplingPreset& p : sampler_preset_registry()) {
                std::printf(" %.*s", static_cast<int>(p.name.size()), p.name.data());
            }
            std::printf("\n");
            std::printf("Dory2 flags: --loops <1..8> recurrent loops (default model config, typically 4); "
                        "--last-loop share 1 KV slot across loops (2.5x smaller KV at K=4); "
                        "--draft-loops <1..loops-1> / --draft-cap <1..8> optional self-speculative MTP (typically slower than AR; leave off for normal use).\n");
            return 0;
        }
    }

    if (ecfg.model_path.empty()) {
        std::fprintf(stderr, "[loom_serve] --model <path> is required\n");
        return 2;
    }
    {
        int child_rc = 0;
        if (maybe_reexec_single_hip_device(ecfg, child_rc)) return child_rc;
    }
    if (state.model_id.empty()) {
        state.model_id = std::filesystem::path(ecfg.model_path).stem().string();
    }

    std::fprintf(stderr, "[loom_serve] loading model %s ...\n", ecfg.model_path.c_str());
    if (Status st = LoomEngine::create(ecfg, state.engine); !st) {
        std::fprintf(stderr, "[loom_serve] engine init failed: %s\n", st.message.c_str());
        return 1;
    }
    std::fprintf(stderr, "[loom_serve] ready: model_id=%s device=%s (%s) max_seq=%u draft=%d vision=%d audio=%d load=%.1fms\n",
                 state.model_id.c_str(), state.engine->device_name().c_str(),
                 state.engine->device_arch().c_str(), state.engine->max_seq(),
                 state.engine->has_draft() ? 1 : 0,
                 state.engine->has_vision() ? 1 : 0,
                 state.engine->has_audio() ? 1 : 0,
                 state.engine->load_ms());

    if (state.use_default_sampling) {
        const std::string mode_l = to_lower(state.default_sampling_mode);
        const std::string& arch = state.engine->model_config().model_type;
        if (mode_l.empty() || mode_l == "auto") {
            const SamplingPresetLookup lk = lookup_sampling_preset(state.model_id, arch, state.default_enable_thinking);
            state.base_sampler_cfg = lk.config;
            if (lk.matched) {
                state.active_sampling_preset = lk.preset;
            } else {
                state.sampling_fallback_used = true;
                std::fprintf(stderr,
                             "[loom_serve] WARNING: no vendor sampling preset found for model='%s' arch='%s'; "
                             "falling back to temp=%.2f top_p=%.2f top_k=%d min_p=%.2f rep_pen=%.2f\n",
                             state.model_id.c_str(), arch.c_str(),
                             lk.config.temperature, lk.config.top_p, lk.config.top_k,
                             lk.config.min_p, lk.config.repetition_penalty);
            }
        } else {
            const SamplingPreset* named = find_sampling_preset_by_name(mode_l);
            if (named) {
                state.active_sampling_preset = named;
                state.base_sampler_cfg = select_preset_config(*named, state.default_enable_thinking);
            } else {
                state.sampling_fallback_used = true;
                state.base_sampler_cfg = fallback_sampling_config();
                std::fprintf(stderr,
                             "[loom_serve] WARNING: unknown sampling preset '%s'; "
                             "falling back to temp=%.2f top_p=%.2f top_k=%d min_p=%.2f rep_pen=%.2f\n",
                             state.default_sampling_mode.c_str(),
                             state.base_sampler_cfg.temperature, state.base_sampler_cfg.top_p,
                             state.base_sampler_cfg.top_k, state.base_sampler_cfg.min_p,
                             state.base_sampler_cfg.repetition_penalty);
            }
        }
        if (state.active_sampling_preset) {
            const SamplerConfig eff = state.resolve_default_sampler(state.default_enable_thinking);
            std::fprintf(stderr,
                         "[loom_serve] sampling preset: %.*s (%.*s, %.*s) "
                         "temp=%.2f top_p=%.2f top_k=%d min_p=%.2f rep_pen=%.2f\n",
                         static_cast<int>(state.active_sampling_preset->name.size()),
                         state.active_sampling_preset->name.data(),
                         static_cast<int>(state.active_sampling_preset->vendor.size()),
                         state.active_sampling_preset->vendor.data(),
                         static_cast<int>(state.active_sampling_preset->source.size()),
                         state.active_sampling_preset->source.data(),
                         eff.temperature, eff.top_p, eff.top_k, eff.min_p, eff.repetition_penalty);
            if (state.active_sampling_preset->has_non_thinking) {
                const SamplerConfig nt = state.resolve_default_sampler(0);
                std::fprintf(stderr,
                             "[loom_serve] sampling preset non-thinking override: "
                             "temp=%.2f top_p=%.2f top_k=%d min_p=%.2f rep_pen=%.2f\n",
                             nt.temperature, nt.top_p, nt.top_k, nt.min_p, nt.repetition_penalty);
            }
        }
    }

#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "[loom_serve] WSAStartup failed\n");
        return 1;
    }
#endif

    SocketFd srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSock) {
        std::fprintf(stderr, "[loom_serve] socket() failed\n");
        return 1;
    }
    int yes = 1;
    (void)setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[loom_serve] invalid --host: %s\n", host.c_str());
        close_sock(srv);
        return 2;
    }
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "[loom_serve] bind(%s:%d) failed\n", host.c_str(), port);
        close_sock(srv);
        return 1;
    }
    if (listen(srv, 64) != 0) {
        std::fprintf(stderr, "[loom_serve] listen() failed\n");
        close_sock(srv);
        return 1;
    }
    std::fprintf(stderr, "[loom_serve] listening on http://%s:%d/v1/responses\n", host.c_str(), port);
    std::fflush(stderr);

    while (true) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        SocketFd cli = accept(srv, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cli == kInvalidSock) continue;
        std::thread([cli, &state]() { handle_connection(cli, state); }).detach();
    }
}
