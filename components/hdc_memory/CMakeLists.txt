idf_component_register(
    SRCS
        "src/hdc_ops.cpp"
        "src/hdc_encoder.cpp"
        "src/hdc_cognitive.cpp"
        "src/hdc_storage.cpp"
        "src/hdc_memory_store.cpp"
    INCLUDE_DIRS "include"
    REQUIRES esp_timer mbedtls esp_hw_support
)

target_compile_features(${COMPONENT_LIB} PUBLIC cxx_std_17)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -Wall -Wextra)
