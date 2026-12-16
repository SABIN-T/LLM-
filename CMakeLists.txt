cmake_minimum_required(VERSION 3.16)

# ESP32-S3 Offline Talking AI Assistant (HDC Memory + TinyLLM + Voice)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/components")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(esp32s3_ai_assistant)
