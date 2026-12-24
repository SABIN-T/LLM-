set(VOICE_IO_SRCS
    "src/voice_frontend.c"
    "src/voice_asr.c"
    "src/voice_tts.c"
    "src/voice_wakeword.c"
    "src/voice_mamba.c"
)

if(ESP_PLATFORM)
    list(APPEND VOICE_IO_SRCS "src/voice_i2s_esp32s3.c")
endif()

idf_component_register(
    SRCS ${VOICE_IO_SRCS}
    INCLUDE_DIRS "include"
    REQUIRES tiny_llm driver esp_partition esp_timer
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -Wall -Wextra)
