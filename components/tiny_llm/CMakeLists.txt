set(TINY_LLM_SRCS
    "src/tiny_llm_simd_ref.c"
    "src/tiny_llm_tokenizer.c"
    "src/tiny_llm_runtime.c"
)

if(IDF_TARGET STREQUAL "esp32s3")
    list(APPEND TINY_LLM_SRCS "src/tiny_llm_simd_esp32s3.S")
endif()

idf_component_register(
    SRCS ${TINY_LLM_SRCS}
    INCLUDE_DIRS "include"
    REQUIRES esp_partition esp_timer
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -Wall -Wextra)
if(IDF_TARGET STREQUAL "esp32s3")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE TINY_LLM_USE_ESP32S3_PIE=1)
endif()
