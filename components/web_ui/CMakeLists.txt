idf_component_register(
    SRCS "src/web_ui.cpp"
    INCLUDE_DIRS "include"
    EMBED_TXTFILES "../../web/index.html"
    REQUIRES esp_http_server esp_wifi esp_netif esp_event esp_timer nvs_flash json hdc_memory
)

target_compile_features(${COMPONENT_LIB} PUBLIC cxx_std_17)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -Wall -Wextra)
