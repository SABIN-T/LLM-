#include "web_ui.hpp"

#include "cJSON.h"
#include "esp_event.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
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

void set_cors_headers(httpd_req_t* req) {
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Headers", "Content-Type");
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
    set_cors_headers(req);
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

/* ---------- HTTP Route Handlers ---------- */

esp_err_t handle_options(httpd_req_t* req) {
    set_cors_headers(req);
    httpd_resp_send(req, nullptr, 0);
    return ESP_OK;
}

esp_err_t handle_root_get(httpd_req_t* req) {
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    size_t len = static_cast<size_t>(_binary_index_html_end - _binary_index_html_start);
    if (len > 0 && _binary_index_html_start[len - 1] == '\0') {
        --len;  /* Strip NUL byte appended by ESP-IDF EMBED_TXTFILES */
    }
    return httpd_resp_send(req, _binary_index_html_start, static_cast<ssize_t>(len));
}

esp_err_t handle_facts_get(httpd_req_t* req) {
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
    const bool ok = s_store ? s_store->clear() : false;
    cJSON* resp = cJSON_CreateObject();
    cJSON_AddBoolToObject(resp, "ok", ok);
    return send_json(req, resp, ok ? "200 OK" : "500 Internal Server Error");
}

esp_err_t handle_facts_delete(httpd_req_t* req) {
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

    ESP_LOGI(TAG, "Wi-Fi SoftAP active: SSID='%s' | Open http://192.168.4.1", cfg.ap_ssid.c_str());
    return true;
}

}  // namespace

bool start(const WebUiConfig& cfg, hdc::HdcMemoryStore* store, WebUiHandlers handlers) {
    if (s_server) return true;
    s_store    = store;
    s_handlers = std::move(handlers);

    if (!init_wifi_softap(cfg)) {
        ESP_LOGE(TAG, "Wi-Fi SoftAP init failed");
        return false;
    }

    httpd_config_t hcfg = HTTPD_DEFAULT_CONFIG();
    hcfg.server_port      = cfg.port;
    hcfg.stack_size       = 10240;  /* Generous stack for HDC query + JSON */
    hcfg.max_uri_handlers = 16;
    hcfg.core_id          = 0;      /* Pin web server to Core 0 (Core 1 stays 100% LLM) */

    if (httpd_start(&s_server, &hcfg) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to start HTTP server");
        return false;
    }

    const httpd_uri_t uris[] = {
        {"/",                HTTP_GET,     handle_root_get,           nullptr},
        {"/api/facts",       HTTP_GET,     handle_facts_get,          nullptr},
        {"/api/facts",       HTTP_POST,    handle_facts_post,         nullptr},
        {"/api/facts",       HTTP_DELETE,  handle_facts_delete,       nullptr},
        {"/api/facts",       HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/facts/batch", HTTP_POST,    handle_facts_batch_post,   nullptr},
        {"/api/facts/batch", HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/facts/clear", HTTP_DELETE,  handle_facts_clear_delete, nullptr},
        {"/api/facts/clear", HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/ask",         HTTP_POST,    handle_ask_post,           nullptr},
        {"/api/ask",         HTTP_OPTIONS, handle_options,            nullptr},
        {"/api/stats",       HTTP_GET,     handle_stats_get,          nullptr},
        {"/api/stats",       HTTP_OPTIONS, handle_options,            nullptr},
    };
    for (const auto& u : uris) {
        httpd_register_uri_handler(s_server, &u);
    }

    ESP_LOGI(TAG, "Web Chat UI serving at http://192.168.4.1:%u", cfg.port);
    return true;
}

void stop() {
    if (s_server) {
        httpd_stop(s_server);
        s_server = nullptr;
    }
}

}  // namespace webui
