#pragma once

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * ESP32-S3-DevKitC-1 N16R8 Default Audio Pinout
 * Avoids Octal PSRAM (GPIO 35-37) and Quad Flash (GPIO 26-32).
 * ============================================================================ */
#define VOICE_SAMPLE_RATE_HZ      16000
#define VOICE_FRAME_HOP_SAMPLES   160     /* 10 ms hop @ 16 kHz */
#define VOICE_FRAME_WIN_SAMPLES   400     /* 25 ms window @ 16 kHz */
#define VOICE_FFT_SIZE            512
#define VOICE_NUM_MEL_BINS        40

/* I2S0 RX: INMP441 Digital MEMS Microphone */
#define VOICE_MIC_I2S_PORT        0
#define VOICE_MIC_BCLK_GPIO       4
#define VOICE_MIC_WS_GPIO         5
#define VOICE_MIC_SD_GPIO         6

/* I2S1 TX: MAX98357A Class-D I2S Amplifier */
#define VOICE_SPK_I2S_PORT        1
#define VOICE_SPK_BCLK_GPIO       15
#define VOICE_SPK_WS_GPIO         16
#define VOICE_SPK_DIN_GPIO        7

/* Voice model flash partition (matches partitions.csv: 0x310000, size 1.875 MB) */
#define VOICE_MODEL_PARTITION     "voice_models"
#define VMOD_MAGIC                0x444F4D56U  /* "VMOD" little-endian */
#define VMOD_VERSION              1U

/*
 * Optional fallback: define USE_ESP_SR=1 in sdkconfig/CMake to swap the
 * open-vocabulary streaming CTC ASR with Espressif ESP-SR (WakeNet9 + MultiNet).
 */
#ifndef USE_ESP_SR
#define USE_ESP_SR 0
#endif

#ifdef __cplusplus
}
#endif
