#pragma once

#include "hdc_memory_store.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace webui {

struct WebAskResponse {
    std::string answer;
    std::string tone = "Calm";
    std::vector<hdc::QueryResult> retrieved_facts;
    int64_t retrieval_us = 0;
    float   ttft_ms      = 0.0f;
    float   decode_tok_s = 0.0f;
    bool    ok           = false;
};

struct WebSystemStats {
    size_t active_facts  = 0;
    size_t hdc_ram_kb    = 0;
    size_t wal_bytes     = 0;
    float  free_psram_mb = 0.0f;
    float  free_sram_kb  = 0.0f;
    bool   llm_loaded    = false;
    float  llm_psram_mb  = 0.0f;
    bool   asr_loaded    = false;
    size_t asr_ram_kb    = 0;
};

struct WebUiConfig {
    std::string ap_ssid     = "ESP32S3-AI-Assistant";
    std::string ap_password = "";  ///< Empty = open local AP; or >= 8 chars for WPA2-PSK
    uint16_t    port        = 80;
};

struct WebUiHandlers {
    std::function<WebAskResponse(const std::string& question, bool speak, const std::string& tone)> on_ask;
    std::function<WebSystemStats()> on_stats;
};

/** Start Wi-Fi SoftAP (http://192.168.4.1) and embedded Chat + Memory HTTP server. */
bool start(const WebUiConfig& cfg, hdc::HdcMemoryStore* store, WebUiHandlers handlers);

/** Stop HTTP server. */
void stop();

}  // namespace webui
