cmake_minimum_required(VERSION 3.16)
project(esp32s3_ai_host_tests LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Stage 1: HDC Memory Layer Host Tests & Benchmark
add_executable(hdc_host_tests
    test_hdc_host.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_ops.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_encoder.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_cognitive.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_storage.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_memory_store.cpp
)
target_include_directories(hdc_host_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/include
)

# Stage 2: TinyLLM C Runtime + Stage 1/2 End-to-End RAG Host Tests
add_executable(llm_host_tests
    test_llm_host.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/tiny_llm/src/tiny_llm_simd_ref.c
    ${CMAKE_CURRENT_LIST_DIR}/../../components/tiny_llm/src/tiny_llm_tokenizer.c
    ${CMAKE_CURRENT_LIST_DIR}/../../components/tiny_llm/src/tiny_llm_runtime.c
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_ops.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_encoder.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_cognitive.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_storage.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_memory_store.cpp
)
target_include_directories(llm_host_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../../components/tiny_llm/include
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/include
)

if (MSVC)
    target_compile_options(hdc_host_tests PRIVATE /O2 /W4)
    target_compile_options(llm_host_tests PRIVATE /O2 /W4)
else()
    target_compile_options(hdc_host_tests PRIVATE -O3 -Wall -Wextra)
    target_compile_options(llm_host_tests PRIVATE -O3 -Wall -Wextra)
    target_link_libraries(llm_host_tests PRIVATE m)
endif()

# Stage 3: Voice Frontend (FFT/Mel/VAD) + Streaming INT8 CTC ASR + Offline Formant TTS
add_executable(voice_host_tests
    test_voice_host.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/voice_io/src/voice_frontend.c
    ${CMAKE_CURRENT_LIST_DIR}/../../components/voice_io/src/voice_asr.c
    ${CMAKE_CURRENT_LIST_DIR}/../../components/voice_io/src/voice_tts.c
    ${CMAKE_CURRENT_LIST_DIR}/../../components/voice_io/src/voice_mamba.c
    ${CMAKE_CURRENT_LIST_DIR}/../../components/tiny_llm/src/tiny_llm_simd_ref.c
)
target_include_directories(voice_host_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../../components/voice_io/include
    ${CMAKE_CURRENT_LIST_DIR}/../../components/tiny_llm/include
)

# On-Device Continual Learning (FQT + Tin-Tin + TinyTrain ProtoNet + FedAvg)
add_executable(learning_host_tests
    test_learning_host.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/on_device_learning/src/on_device_learner.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_ops.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/src/hdc_encoder.cpp
)
target_include_directories(learning_host_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../../components/on_device_learning/include
    ${CMAKE_CURRENT_LIST_DIR}/../../components/hdc_memory/include
)
if (MSVC)
    target_compile_options(learning_host_tests PRIVATE /O2 /W4)
else()
    target_compile_options(learning_host_tests PRIVATE -O3 -Wall -Wextra)
    target_link_libraries(learning_host_tests PRIVATE m)
endif()
if (MSVC)
    target_compile_options(voice_host_tests PRIVATE /O2 /W4)
else()
    target_compile_options(voice_host_tests PRIVATE -O3 -Wall -Wextra)
    target_link_libraries(voice_host_tests PRIVATE m)
endif()
