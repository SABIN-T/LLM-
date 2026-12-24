#include "web_ui.hpp"

#include "cJSON.h"
#include "esp_event.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs_flash.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

/* Embedded single-file web UI (web/index.html) stored in Flash .rodata (0 bytes PSRAM) */
extern const char _binary_index_html_start[] asm("_binary_index_html_start");
extern const char _binary_index_html_end[]   asm("_binary_index_html_end");

namespace webui {

namespace {

const char* TAG = "WEB_UI";

httpd_handle_t       s_server = nullptr;
hdc::HdcMemoryStore* s_store  = nullptr;
WebUiHandlers        s_handlers;
std::string          s_student_pin    = "2026";
std::string          s_allowed_origin = "http://192.168.4.1";
int                  s_failed_pin_attempts = 0;
int64_t              s_lockout_until_us    = 0;

constexpr int     kMaxFailedPinAttempts = 5;
constexpr int64_t kPinLockoutDurationUs = 30LL * 1000000LL;  /* 30-second brute-force cooldown */

void set_security_and_cors_headers(httpd_req_t* req) {
    /* Lock CORS strictly to the ESP32-S3 SoftAP origin (never wildcard '*') */
    const char* origin_hdr = s_allowed_origin.empty() ? "http://192.168.4.1" : s_allowed_origin.c_str();
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", origin_hdr);
    httpd_resp_set_hdr(req, "Vary", "Origin");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Headers", "Content-Type, X-Auth-Pin");
    httpd_resp_set_hdr(req, "X-Content-Type-Options", "nosniff");
    httpd_resp_set_hdr(req, "X-Frame-Options", "DENY");
    httpd_resp_set_hdr(req, "Referrer-Policy", "no-referrer");
}

bool pin_matches_consttime(const std::string& candidate, const std::string& expected) {
    if (expected.empty()) return true;
    const size_t len_a = candidate.size();
    const size_t len_b = expected.size();
    const size_t max_len = std::max(len_a, len_b);
    uint8_t diff = static_cast<uint8_t>(len_a ^ len_b);
    for (size_t i = 0; i < max_len; ++i) {
        const uint8_t ca = (i < len_a) ? static_cast<uint8_t>(candidate[i]) : 0U;
        const uint8_t cb = (i < len_b) ? static_cast<uint8_t>(expected[i]) : 0U;
        diff |= static_cast<uint8_t>(ca ^ cb);
    }
    return diff == 0U;
}

int64_t pin_lockout_remaining_s() {
    const int64_t now = esp_timer_get_time();
    if (s_lockout_until_us > now) {
        return (s_lockout_until_us - now + 999999LL) / 1000000LL;
    }
    return 0;
}

bool read_pin_header(httpd_req_t* req, std::string& out_pin) {
    out_pin.clear();
    const size_t len = httpd_req_get_hdr_value_len(req, "X-Auth-Pin");
    if (len == 0 || len > 32) return false;
    char buf[40] = {};
    if (httpd_req_get_hdr_value_str(req, "X-Auth-Pin", buf, sizeof(buf)) != ESP_OK) {
        return false;
    }
    out_pin.assign(buf);
    return !out_pin.empty();
}

enum class PinCheckResult {
    Ok = 0,
    Unauthorized,
    LockedOut
};

PinCheckResult verify_pin_candidate(const std::string& candidate) {
    if (s_student_pin.empty()) return PinCheckResult::Ok;
    if (pin_lockout_remaining_s() > 0) {
        return PinCheckResult::LockedOut;
    }
    if (pin_matches_consttime(candidate, s_student_pin)) {
        s_failed_pin_attempts = 0;
        s_lockout_until_us    = 0;
        return PinCheckResult::Ok;
    }
    ++s_failed_pin_attempts;
    if (s_failed_pin_attempts >= kMaxFailedPinAttempts) {
        s_lockout_until_us    = esp_timer_get_time() + kPinLockoutDurationUs;
        s_failed_pin_attempts = 0;
        ESP_LOGW(TAG, "PIN brute-force lockout triggered for 30 seconds");
        return PinCheckResult::LockedOut;
    }
    return PinCheckResult::Unauthorized;
}

bool read_body(httpd_req_t* req, std::string& out, size_t max_bytes = 2048) {
    if (req->content_len <= 0 || static_cast<size_t>(req->content_len) > max_bytes) {
        return false;
    }
    out.resize(static_cast<size_t>(req->content_len));
    size_t received = 0;
    while (received < out.size()) {
        const int r = httpd_req_recv(req, out.data() + received, out.size() - received);
        if (r <= 0) {
            if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
            return false;
        }
        received += static_cast<size_t>(r);
    }
    return true;
}

std::string url_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            char hex[3] = {in[i + 1], in[i + 2], '\0'};
            out.push_back(static_cast<char>(std::strtol(hex, nullptr, 16)));
            i += 2;
        } else if (in[i] == '+') {
            out.push_back(' ');
        } else {
            out.push_back(in[i]);
        }
    }
    return out;
}

esp_err_t send_json(httpd_req_t* req, cJSON* root, const char* status = "200 OK") {
    set_security_and_cors_headers(req);
    httpd_resp_set_status(req, status);
    httpd_resp_set_type(req, "application/json");
    char* str = cJSON_PrintUnformatted(root);
    esp_err_t err = ESP_FAIL;
    if (str) {
        err = httpd_resp_sendstr(req, str);
        cJSON_free(str);
    }
    cJSON_Delete(root);
    return err;
}

bool require_pin_or_reject(httpd_req_t* req, esp_err_t* out_err) {
    if (s_student_pin.empty()) return true;
    std::string supplied;
    read_pin_header(req, supplied);
    const PinCheckResult res = verify_pin_candidate(supplied);
    if (res == PinCheckResult::Ok) return true;

    cJSON* err = cJSON_CreateObject();
    if (res == PinCheckResult::LockedOut) {
        const int64_t wait_s = pin_lockout_remaining_s();
        cJSON_AddStringToObject(err, "error", "Too many wrong PIN attempts. Locked temporarily.");
        cJSON_AddBoolToObject(err, "locked", true);
        cJSON_AddNumberToObject(err, "retry_after_s", static_cast<double>(wait_s));
        *out_err = send_json(req, err, "429 Too Many Requests");
    } else {
        cJSON_AddStringToObject(err, "error", "Student Lock PIN required or invalid.");
        cJSON_AddBoolToObject(err, "pin_required", true);
        *out_err = send_json(req, err, "401 Unauthorized");
    }
    return false;
}

/* ---------- HTTP Route Handlers ---------- */

esp_err_t handle_options(httpd_req_t* req) {
    set_security_and_cors_headers(req);
    httpd_resp_send(req, nullptr, 0);
    return ESP_OK;
}

esp_err_t handle_root_get(httpd_req_t* req) {
    set_security_and_cors_headers(req);
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    size_t len = static_cast<size_t>(_binary_index_html_end - _binary_index_html_start);
    if (len > 0 && _binary_index_html_start[len - 1] == '\0') {
        --len;  /* Strip NUL byte appended by ESP-IDF EMBED_TXTFILES */
    }
    return httpd_resp_send(req, _binary_index_html_start, static_cast<ssize_t>(len));
}

esp_err_t handle_auth_status_get(httpd_req_t* req) {
    cJSON* root = cJSON_CreateObject();
    const int64_t wait_s = pin_lockout_remaining_s();
    cJSON_AddBoolToObject(root, "pin_required", !s_student_pin.empty());
    cJSON_AddBoolToObject(root, "locked", wait_s > 0);
    cJSON_AddNumberToObject(root, "retry_after_s", static_cast<double>(wait_s));
    return send_json(req, root);
}

esp_err_t handle_auth_verify_post(httpd_req_t* req) {
    std::string supplied;
    if (!read_pin_header(req, supplied)) {
        std::string body;
        if (read_body(req, body, 256)) {
            cJSON* parsed = cJSON_Parse(body.c_str());
            const cJSON* jpin = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "pin") : nullptr;
            if (cJSON_IsString(jpin)) supplied = jpin->valuestring;
            if (parsed) cJSON_Delete(parsed);
        }
    }
    const PinCheckResult res = verify_pin_candidate(supplied);
    cJSON* root = cJSON_CreateObject();
    if (res == PinCheckResult::Ok) {
        cJSON_AddBoolToObject(root, "ok", true);
        return send_json(req, root, "200 OK");
    }
    if (res == PinCheckResult::LockedOut) {
        cJSON_AddBoolToObject(root, "ok", false);
        cJSON_AddBoolToObject(root, "locked", true);
        cJSON_AddNumberToObject(root, "retry_after_s", static_cast<double>(pin_lockout_remaining_s()));
        cJSON_AddStringToObject(root, "error", "Too many wrong PIN attempts. Wait before retrying.");
        return send_json(req, root, "429 Too Many Requests");
    }
    cJSON_AddBoolToObject(root, "ok", false);
    cJSON_AddStringToObject(root, "error", "Incorrect Student Lock PIN.");
    return send_json(req, root, "401 Unauthorized");
}

esp_err_t handle_facts_get(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    cJSON* root = cJSON_CreateObject();
    cJSON* arr  = cJSON_AddArrayToObject(root, "facts");
    if (s_store) {
        for (const auto& f : s_store->list_facts()) {
            cJSON* obj = cJSON_CreateObject();
            cJSON_AddStringToObject(obj, "id", f.id.c_str());
            cJSON_AddStringToObject(obj, "text", f.text.c_str());
            cJSON_AddItemToArray(arr, obj);
        }
    }
    return send_json(req, root);
}

esp_err_t handle_facts_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    std::string body;
    if (!read_body(req, body)) {
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Invalid or oversized body");
        return send_json(req, err, "400 Bad Request");
    }

    cJSON* parsed = cJSON_Parse(body.c_str());
    const cJSON* jid   = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "id") : nullptr;
    const cJSON* jtext = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "text") : nullptr;

    bool ok = false;
    if (s_store && cJSON_IsString(jid) && cJSON_IsString(jtext)) {
        ok = s_store->add_fact(jid->valuestring, jtext->valuestring);
    }
    if (parsed) cJSON_Delete(parsed);

    cJSON* resp = cJSON_CreateObject();
    cJSON_AddBoolToObject(resp, "ok", ok);
    return send_json(req, resp, ok ? "200 OK" : "400 Bad Request");
}

esp_err_t handle_facts_batch_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    std::string body;
    if (!read_body(req, body, 16384)) {
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Invalid or oversized batch body (max 16 KB)");
        return send_json(req, err, "400 Bad Request");
    }

    cJSON* parsed = cJSON_Parse(body.c_str());
    const cJSON* arr = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "facts") : nullptr;
    int added = 0;
    if (s_store && cJSON_IsArray(arr)) {
        const cJSON* item = nullptr;
        cJSON_ArrayForEach(item, arr) {
            const cJSON* jid   = cJSON_GetObjectItemCaseSensitive(item, "id");
            const cJSON* jtext = cJSON_GetObjectItemCaseSensitive(item, "text");
            if (cJSON_IsString(jid) && cJSON_IsString(jtext)) {
                if (s_store->add_fact(jid->valuestring, jtext->valuestring)) {
                    ++added;
                }
            }
        }
    }
    if (parsed) cJSON_Delete(parsed);

    cJSON* resp = cJSON_CreateObject();
    cJSON_AddBoolToObject(resp, "ok", added > 0);
    cJSON_AddNumberToObject(resp, "added", added);
    return send_json(req, resp);
}

esp_err_t handle_facts_clear_delete(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    const bool ok = s_store ? s_store->clear() : false;
    cJSON* resp = cJSON_CreateObject();
    cJSON_AddBoolToObject(resp, "ok", ok);
    return send_json(req, resp, ok ? "200 OK" : "500 Internal Server Error");
}

esp_err_t handle_facts_delete(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    char query_buf[160] = {};
    char id_buf[96]     = {};
    bool ok = false;
    if (httpd_req_get_url_query_str(req, query_buf, sizeof(query_buf)) == ESP_OK &&
        httpd_query_key_value(query_buf, "id", id_buf, sizeof(id_buf)) == ESP_OK &&
        s_store) {
        ok = s_store->delete_fact(url_decode(id_buf));
    }
    cJSON* resp = cJSON_CreateObject();
    cJSON_AddBoolToObject(resp, "ok", ok);
    return send_json(req, resp, ok ? "200 OK" : "404 Not Found");
}

esp_err_t handle_ask_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    std::string body;
    if (!read_body(req, body)) {
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Empty or invalid request");
        return send_json(req, err, "400 Bad Request");
    }

    cJSON* parsed = cJSON_Parse(body.c_str());
    const cJSON* jq     = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "question") : nullptr;
    const cJSON* jspeak = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "speak") : nullptr;
    const cJSON* jtone  = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "tone") : nullptr;

    if (!parsed || !cJSON_IsString(jq) || !s_handlers.on_ask) {
        if (parsed) cJSON_Delete(parsed);
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Missing question or handler");
        return send_json(req, err, "400 Bad Request");
    }

    const std::string question = jq->valuestring;
    const bool speak = cJSON_IsBool(jspeak) ? cJSON_IsTrue(jspeak) : false;
    const std::string tone = cJSON_IsString(jtone) ? jtone->valuestring : "auto";
    cJSON_Delete(parsed);

    const WebAskResponse ans = s_handlers.on_ask(question, speak, tone);

    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", ans.ok);
    cJSON_AddStringToObject(root, "answer", ans.answer.c_str());
    cJSON_AddStringToObject(root, "tone", ans.tone.c_str());
    cJSON_AddNumberToObject(root, "retrieval_us", static_cast<double>(ans.retrieval_us));
    cJSON_AddNumberToObject(root, "ttft_ms", static_cast<double>(ans.ttft_ms));
    cJSON_AddNumberToObject(root, "decode_tok_s", static_cast<double>(ans.decode_tok_s));

    cJSON* farr = cJSON_AddArrayToObject(root, "facts");
    for (const auto& f : ans.retrieved_facts) {
        cJSON* fo = cJSON_CreateObject();
        cJSON_AddStringToObject(fo, "id", f.id.c_str());
        cJSON_AddStringToObject(fo, "text", f.text.c_str());
        cJSON_AddNumberToObject(fo, "sim", static_cast<double>(f.similarity));
        cJSON_AddItemToArray(farr, fo);
    }
    return send_json(req, root);
}

esp_err_t handle_stats_get(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    WebSystemStats st{};
    if (s_handlers.on_stats) st = s_handlers.on_stats();

    cJSON* root = cJSON_CreateObject();
    cJSON_AddNumberToObject(root, "active_facts", static_cast<double>(st.active_facts));
    cJSON_AddNumberToObject(root, "hdc_ram_kb", static_cast<double>(st.hdc_ram_kb));
    cJSON_AddNumberToObject(root, "wal_bytes", static_cast<double>(st.wal_bytes));
    cJSON_AddNumberToObject(root, "free_psram_mb", static_cast<double>(st.free_psram_mb));
    cJSON_AddNumberToObject(root, "free_sram_kb", static_cast<double>(st.free_sram_kb));
    cJSON_AddBoolToObject(root, "llm_loaded", st.llm_loaded);
    cJSON_AddNumberToObject(root, "llm_psram_mb", static_cast<double>(st.llm_psram_mb));
    cJSON_AddBoolToObject(root, "asr_loaded", st.asr_loaded);
    cJSON_AddNumberToObject(root, "asr_ram_kb", static_cast<double>(st.asr_ram_kb));
    return send_json(req, root);
}

esp_err_t send_raw_json(httpd_req_t* req, const std::string& json_str, const char* status = "200 OK") {
    set_security_and_cors_headers(req);
    httpd_resp_set_status(req, status);
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_send(req, json_str.data(), static_cast<ssize_t>(json_str.size()));
}

esp_err_t handle_feedback_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    std::string body;
    if (!read_body(req, body, 1024)) {
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Invalid feedback payload");
        return send_json(req, err, "400 Bad Request");
    }
    cJSON* parsed = cJSON_Parse(body.c_str());
    const cJSON* jq   = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "question") : nullptr;
    const cJSON* jag  = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "agent") : nullptr;
    const cJSON* jpos = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "positive") : nullptr;
    bool ok = false;
    if (s_handlers.on_feedback && cJSON_IsString(jq) && cJSON_IsString(jag)) {
        const bool pos = cJSON_IsBool(jpos) ? cJSON_IsTrue(jpos) : true;
        ok = s_handlers.on_feedback(jq->valuestring, jag->valuestring, pos);
    }
    if (parsed) cJSON_Delete(parsed);
    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", ok);
    return send_json(req, root, ok ? "200 OK" : "400 Bad Request");
}

esp_err_t handle_learning_stats_get(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    const std::string out = s_handlers.on_learning_stats ? s_handlers.on_learning_stats() : "{}";
    return send_raw_json(req, out);
}

esp_err_t handle_interrupt_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    const bool interrupted = s_handlers.on_interrupt ? s_handlers.on_interrupt() : false;
    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", true);
    cJSON_AddBoolToObject(root, "interrupted", interrupted);
    return send_json(req, root);
}

esp_err_t handle_persona_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    std::string body;
    if (!read_body(req, body, 512)) {
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Invalid persona payload");
        return send_json(req, err, "400 Bad Request");
    }
    cJSON* parsed = cJSON_Parse(body.c_str());
    const cJSON* jlvl = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "level") : nullptr;
    const cJSON* jvoi = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "voice") : nullptr;
    const std::string level = cJSON_IsString(jlvl) ? jlvl->valuestring : "degree";
    const std::string voice = cJSON_IsString(jvoi) ? jvoi->valuestring : "mentor";
    if (parsed) cJSON_Delete(parsed);
    const bool ok = s_handlers.on_persona ? s_handlers.on_persona(level, voice) : false;
    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", ok);
    return send_json(req, root, ok ? "200 OK" : "400 Bad Request");
}

esp_err_t handle_learning_export_get(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    const std::string out = s_handlers.on_learning_export ? s_handlers.on_learning_export() : "{}";
    return send_raw_json(req, out);
}

esp_err_t handle_interrupt_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    const bool interrupted = s_handlers.on_interrupt ? s_handlers.on_interrupt() : false;
    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", true);
    cJSON_AddBoolToObject(root, "interrupted", interrupted);
    return send_json(req, root);
}

esp_err_t handle_persona_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    std::string body;
    if (!read_body(req, body, 512)) {
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Invalid persona payload");
        return send_json(req, err, "400 Bad Request");
    }
    cJSON* parsed = cJSON_Parse(body.c_str());
    const cJSON* jlvl = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "level") : nullptr;
    const cJSON* jvoi = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "voice") : nullptr;
    const std::string level = cJSON_IsString(jlvl) ? jlvl->valuestring : "degree";
    const std::string voice = cJSON_IsString(jvoi) ? jvoi->valuestring : "mentor";
    if (parsed) cJSON_Delete(parsed);
    const bool ok = s_handlers.on_persona ? s_handlers.on_persona(level, voice) : false;
    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", ok);
    return send_json(req, root, ok ? "200 OK" : "400 Bad Request");
}

esp_err_t handle_learning_fedavg_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    std::string body;
    if (!read_body(req, body, 8192)) {
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Invalid or oversized FedAvg packet");
        return send_json(req, err, "400 Bad Request");
    }
    float peer_weight = 0.5f;
    cJSON* parsed = cJSON_Parse(body.c_str());
    const cJSON* jw = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "weight") : nullptr;
    if (cJSON_IsNumber(jw)) peer_weight = static_cast<float>(jw->valuedouble);
    if (parsed) cJSON_Delete(parsed);

    const bool ok = s_handlers.on_learning_fedavg ? s_handlers.on_learning_fedavg(body, peer_weight) : false;
    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", ok);
    return send_json(req, root, ok ? "200 OK" : "400 Bad Request");
}

esp_err_t handle_kg_get(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    char qbuf[256] = {};
    char topic[96] = {};
    char a[48] = {}, b[48] = {}, c[48] = {};
    if (httpd_req_get_url_query_str(req, qbuf, sizeof(qbuf)) == ESP_OK) {
        httpd_query_key_value(qbuf, "topic", topic, sizeof(topic));
        httpd_query_key_value(qbuf, "a", a, sizeof(a));
        httpd_query_key_value(qbuf, "b", b, sizeof(b));
        httpd_query_key_value(qbuf, "c", c, sizeof(c));
    }
    const std::string out = s_handlers.on_kg_query
        ? s_handlers.on_kg_query(url_decode(topic), url_decode(a), url_decode(b), url_decode(c))
        : "{}";
    return send_raw_json(req, out);
}

esp_err_t handle_interrupt_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    const bool interrupted = s_handlers.on_interrupt ? s_handlers.on_interrupt() : false;
    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", true);
    cJSON_AddBoolToObject(root, "interrupted", interrupted);
    return send_json(req, root);
}

esp_err_t handle_persona_post(httpd_req_t* req) {
    esp_err_t auth_err = ESP_OK;
    if (!require_pin_or_reject(req, &auth_err)) return auth_err;
    std::string body;
    if (!read_body(req, body, 512)) {
        cJSON* err = cJSON_CreateObject();
        cJSON_AddStringToObject(err, "error", "Invalid persona payload");
        return send_json(req, err, "400 Bad Request");
    }
    cJSON* parsed = cJSON_Parse(body.c_str());
    const cJSON* jlvl = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "level") : nullptr;
    const cJSON* jvoi = parsed ? cJSON_GetObjectItemCaseSensitive(parsed, "voice") : nullptr;
    const std::string level = cJSON_IsString(jlvl) ? jlvl->valuestring : "degree";
    const std::string voice = cJSON_IsString(jvoi) ? jvoi->valuestring : "mentor";
    if (parsed) cJSON_Delete(parsed);
    const bool ok = s_handlers.on_persona ? s_handlers.on_persona(level, voice) : false;
    cJSON* root = cJSON_CreateObject();
    cJSON_AddBoolToObject(root, "ok", ok);
    return send_json(req, root, ok ? "200 OK" : "400 Bad Request");
}

bool init_wifi_softap(const WebUiConfig& cfg) {
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    if (ret != ESP_OK) return false;

    ESP_ERROR_CHECK(esp_netif_init());
    esp_err_t loop_err = esp_event_loop_create_default();
    if (loop_err != ESP_OK && loop_err != ESP_ERR_INVALID_STATE) {
        return false;
    }
    esp_netif_create_default_wifi_ap();

    wifi_init_config_t wcfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&wcfg));

    wifi_config_t ap_cfg = {};
    const size_t ssid_len = std::min(cfg.ap_ssid.size(), sizeof(ap_cfg.ap.ssid) - 1);
    std::memcpy(ap_cfg.ap.ssid, cfg.ap_ssid.data(), ssid_len);
    ap_cfg.ap.ssid_len       = static_cast<uint8_t>(ssid_len);
    ap_cfg.ap.channel        = 1;
    ap_cfg.ap.max_connection = 4;

    if (cfg.ap_password.size() >= 8) {
        const size_t pw_len = std::min(cfg.ap_password.size(), sizeof(ap_cfg.ap.password) - 1);
        std::memcpy(ap_cfg.ap.password, cfg.ap_password.data(), pw_len);
        ap_cfg.ap.authmode = WIFI_AUTH_WPA2_PSK;
    } else {
        ap_cfg.ap.authmode = WIFI_AUTH_OPEN;
    }

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_LOGI(TAG, "Wi-Fi SoftAP active: SSID='%s' (%s) | Open http://192.168.4.1",
             cfg.ap_ssid.c_str(),
             cfg.ap_password.size() >= 8 ? "WPA2-PSK protected" : "OPEN");
    return true;
}

}  // namespace

bool start(const WebUiConfig& cfg, hdc::HdcMemoryStore* store, WebUiHandlers handlers) {
    if (s_server) return true;
    s_store          = store;
    s_handlers       = std::move(handlers);
    s_student_pin    = cfg.student_pin;
    s_allowed_origin = cfg.allowed_origin.empty() ? "http://192.168.4.1" : cfg.allowed_origin;
    s_failed_pin_attempts = 0;
    s_lockout_until_us    = 0;

    if (!init_wifi_softap(cfg)) {
        ESP_LOGE(TAG, "Wi-Fi SoftAP init failed");
        return false;
    }

    httpd_config_t hcfg = HTTPD_DEFAULT_CONFIG();
    hcfg.server_port      = cfg.port;
    hcfg.stack_size       = 10240;  /* Generous stack for HDC query + JSON */
    hcfg.max_uri_handlers = 36;
    hcfg.core_id          = 0;      /* Pin web server to Core 0 (Core 1 stays 100% LLM) */

    if (httpd_start(&s_server, &hcfg) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to start HTTP server");
        return false;
    }

    const httpd_uri_t uris[] = {
        {"/",                HTTP_GET,     handle_root_get,           nullptr},
        {"/api/auth/status", HTTP_GET,     handle_auth_status_get,    nullptr},
        {"/api/auth/status", HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/auth/verify", HTTP_POST,    handle_auth_verify_post,   nullptr},
        {"/api/auth/verify", HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/facts",       HTTP_GET,     handle_facts_get,          nullptr},
        {"/api/facts",       HTTP_POST,    handle_facts_post,         nullptr},
        {"/api/facts",       HTTP_DELETE,  handle_facts_delete,       nullptr},
        {"/api/facts",       HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/facts/batch", HTTP_POST,    handle_facts_batch_post,   nullptr},
        {"/api/facts/batch", HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/facts/clear", HTTP_DELETE,  handle_facts_clear_delete, nullptr},
        {"/api/facts/clear", HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/ask",             HTTP_POST,    handle_ask_post,             nullptr},
        {"/api/ask",             HTTP_OPTIONS, handle_options,              nullptr},
        {"/api/stats",           HTTP_GET,     handle_stats_get,            nullptr},
        {"/api/stats",           HTTP_OPTIONS, handle_options,              nullptr},
        {"/api/feedback",        HTTP_POST,    handle_feedback_post,        nullptr},
        {"/api/feedback",        HTTP_OPTIONS, handle_options,              nullptr},
        {"/api/learning/stats",  HTTP_GET,     handle_learning_stats_get,   nullptr},
        {"/api/learning/stats",  HTTP_OPTIONS, handle_options,              nullptr},
        {"/api/learning/export", HTTP_GET,     handle_learning_export_get,  nullptr},
        {"/api/learning/export", HTTP_OPTIONS, handle_options,              nullptr},
        {"/api/learning/fedavg", HTTP_POST,    handle_learning_fedavg_post, nullptr},
        {"/api/learning/fedavg", HTTP_OPTIONS, handle_options,              nullptr},
        {"/api/kg",              HTTP_GET,     handle_kg_get,               nullptr},
        {"/api/kg",              HTTP_OPTIONS, handle_options,              nullptr},
        {"/api/interrupt",       HTTP_POST,    handle_interrupt_post,       nullptr},
        {"/api/interrupt",       HTTP_OPTIONS, handle_options,              nullptr},
        {"/api/persona",         HTTP_POST,    handle_persona_post,         nullptr},
        {"/api/persona",         HTTP_OPTIONS, handle_options,              nullptr},
    };
    for (const auto& u : uris) {
        httpd_register_uri_handler(s_server, &u);
    }

    ESP_LOGI(TAG, "Web Chat UI serving at http://192.168.4.1:%u (Student PIN: %s)",
             cfg.port, s_student_pin.empty() ? "OFF" : "ENABLED");
    return true;
}

bool set_student_pin(const std::string& new_pin) {
    if (!new_pin.empty() && (new_pin.size() < 4 || new_pin.size() > 16)) {
        return false;
    }
    s_student_pin         = new_pin;
    s_failed_pin_attempts = 0;
    s_lockout_until_us    = 0;
    ESP_LOGI(TAG, "Student Lock PIN updated (%s)", s_student_pin.empty() ? "DISABLED" : "ENABLED");
    return true;
}

bool is_pin_enabled() {
    return !s_student_pin.empty();
}

void stop() {
    if (s_server) {
        httpd_stop(s_server);
        s_server = nullptr;
    }
}

}  // namespace webui
