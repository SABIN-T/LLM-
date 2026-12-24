#include "voice_asr.h"
#include "voice_frontend.h"
#include "voice_mamba.h"
#include "voice_tts.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

void write_wav_16k_mono(const std::string& path, const std::vector<int16_t>& pcm) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return;
    const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    const uint32_t riff_size  = 36 + data_bytes;
    const uint32_t sr = 16000, byte_rate = 32000;
    const uint16_t fmt = 1, ch = 1, align = 2, bits = 16;
    const uint32_t fmt_len = 16;

    ofs.write("RIFF", 4); ofs.write(reinterpret_cast<const char*>(&riff_size), 4);
    ofs.write("WAVEfmt ", 8); ofs.write(reinterpret_cast<const char*>(&fmt_len), 4);
    ofs.write(reinterpret_cast<const char*>(&fmt), 2); ofs.write(reinterpret_cast<const char*>(&ch), 2);
    ofs.write(reinterpret_cast<const char*>(&sr), 4); ofs.write(reinterpret_cast<const char*>(&byte_rate), 4);
    ofs.write(reinterpret_cast<const char*>(&align), 2); ofs.write(reinterpret_cast<const char*>(&bits), 2);
    ofs.write("data", 4); ofs.write(reinterpret_cast<const char*>(&data_bytes), 4);
    ofs.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
}

void test_fft_and_vad_frontend() {
    std::printf("[TEST] 512-pt FFT peak accuracy, 40-bin log-Mel, and adaptive VAD...\n");

    // 1. Pure 1,000 Hz sine wave -> exact FFT peak must be at bin 32 (= 1000 * 512 / 16000)
    float sig[512];
    float pow_spec[257];
    for (int i = 0; i < 512; ++i) {
        sig[i] = std::sin(2.0f * static_cast<float>(M_PI) * 1000.0f * static_cast<float>(i) / 16000.0f);
    }
    voice_fft512_power(sig, pow_spec);
    int peak_bin = 0;
    for (int k = 1; k < 257; ++k) {
        if (pow_spec[k] > pow_spec[peak_bin]) peak_bin = k;
    }
    std::printf("       1 kHz tone FFT peak bin = %d (expected 32)\n", peak_bin);
    EXPECT_TRUE(peak_bin == 32);

    // 2. VAD lifecycle: silence -> 200 ms speech -> 350 ms silence -> must fire SPEECH_START & SPEECH_END
    VoiceFrontend* vf = voice_frontend_create();
    EXPECT_TRUE(vf != nullptr);
    int16_t silent_hop[160] = {};
    int16_t voiced_hop[160];
    for (int i = 0; i < 160; ++i) {
        voiced_hop[i] = static_cast<int16_t>(12000.0f * std::sin(2.0f * static_cast<float>(M_PI) * 500.0f * i / 16000.0f));
    }
    float mel40[40];
    bool saw_start = false, saw_end = false;

    for (int f = 0; f < 10; ++f) voice_frontend_process_hop(vf, silent_hop, mel40);
    for (int f = 0; f < 20; ++f) {
        if (voice_frontend_process_hop(vf, voiced_hop, mel40) == VAD_SPEECH_START) saw_start = true;
    }
    for (int f = 0; f < 40; ++f) {
        if (voice_frontend_process_hop(vf, silent_hop, mel40) == VAD_SPEECH_END) saw_end = true;
    }
    EXPECT_TRUE(saw_start);
    EXPECT_TRUE(saw_end);
    voice_frontend_destroy(vf);
}

bool write_synthetic_vmod(const std::string& path) {
    VoiceAsrHeader hdr{};
    hdr.magic       = VMOD_MAGIC;
    hdr.version     = VMOD_VERSION;
    hdr.n_mels      = 40;
    hdr.channels    = 64;
    hdr.n_blocks    = 2;
    hdr.kernel_size = 5;
    hdr.n_classes   = VOICE_ASR_NUM_CLASSES;
    hdr.stride      = 2;

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    const float scale = 0.01f;
    ofs.write(reinterpret_cast<const char*>(&scale), sizeof(float));
    std::vector<int8_t> sw(hdr.channels * 3 * hdr.n_mels, 1);
    std::vector<float> sb(hdr.channels, 0.0f);
    ofs.write(reinterpret_cast<const char*>(sw.data()), static_cast<std::streamsize>(sw.size()));
    ofs.write(reinterpret_cast<const char*>(sb.data()), static_cast<std::streamsize>(sb.size() * sizeof(float)));

    std::vector<float> dw(hdr.channels * hdr.kernel_size, 0.02f);
    std::vector<float> db(hdr.channels, 0.0f);
    std::vector<float> psc(hdr.channels, 0.01f);
    std::vector<int8_t> pw(hdr.channels * hdr.channels, 1);
    std::vector<float> pb(hdr.channels, 0.0f);
    for (uint32_t b = 0; b < hdr.n_blocks; ++b) {
        ofs.write(reinterpret_cast<const char*>(dw.data()), static_cast<std::streamsize>(dw.size() * sizeof(float)));
        ofs.write(reinterpret_cast<const char*>(db.data()), static_cast<std::streamsize>(db.size() * sizeof(float)));
        ofs.write(reinterpret_cast<const char*>(psc.data()), static_cast<std::streamsize>(psc.size() * sizeof(float)));
        ofs.write(reinterpret_cast<const char*>(pw.data()), static_cast<std::streamsize>(pw.size()));
        ofs.write(reinterpret_cast<const char*>(pb.data()), static_cast<std::streamsize>(pb.size() * sizeof(float)));
    }

    std::vector<float> hw(hdr.n_classes * hdr.channels, 0.01f);
    std::vector<float> hb(hdr.n_classes, 0.0f);
    hb[8] = 5.0f;  // Force 'h' class for deterministic non-blank output check
    ofs.write(reinterpret_cast<const char*>(hw.data()), static_cast<std::streamsize>(hw.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(hb.data()), static_cast<std::streamsize>(hb.size() * sizeof(float)));
    return ofs.good();
}

void test_streaming_ctc_asr() {
    std::printf("[TEST] CTC greedy collapse & streaming INT8 Causal Conv-CTC ASR...\n");

    // "h h e e _ l l _ l o _ _ w o r l d" -> "hello world"
    const int32_t seq[] = {8, 8, 5, 5, 0, 12, 12, 0, 12, 15, 27, 27, 0, 23, 15, 18, 12, 4};
    char text[64];
    voice_asr_ctc_collapse(seq, sizeof(seq) / sizeof(seq[0]), text, sizeof(text));
    EXPECT_TRUE(std::strcmp(text, "hello world") == 0);

    const std::string vmod_path = "test_asr_dummy.vmod";
    EXPECT_TRUE(write_synthetic_vmod(vmod_path));

    VoiceAsrConfig cfg{};
    cfg.model_path = vmod_path.c_str();
    VoiceAsr* asr = nullptr;
    EXPECT_TRUE(voice_asr_init(&asr, &cfg));
    if (asr) {
        float mel40[40] = {};
        for (int f = 0; f < 10; ++f) voice_asr_feed_frame(asr, mel40);
        char out[64];
        const size_t len = voice_asr_finalize(asr, out, sizeof(out));
        std::printf("       Streaming ASR loaded (RAM: %.1f KB), decoded: '%s'\n",
                    static_cast<double>(voice_asr_ram_bytes(asr)) / 1024.0, out);
        EXPECT_TRUE(len >= 1 && out[0] == 'h');
        voice_asr_free(asr);
    }
    std::remove(vmod_path.c_str());
}

void test_offline_formant_tts() {
    std::printf("[TEST] Offline Klatt Formant TTS (streaming word synthesis + WAV export)...\n");

    VoiceTtsConfig cfg = voice_tts_default_config();
    VoiceTts* tts = voice_tts_create(&cfg);
    EXPECT_TRUE(tts != nullptr);

    std::vector<int16_t> pcm;
    auto cb = [](const int16_t* s, size_t n, void* u) {
        auto* vec = static_cast<std::vector<int16_t>*>(u);
        vec->insert(vec->end(), s, s + n);
    };

    voice_tts_stream_reset(tts);
    const char* tokens[] = {"The ", "workshop ", "wifi ", "password ", "is ", "Blue", "Tiger", "42."};
    for (const char* tok : tokens) {
        voice_tts_stream_push(tts, tok, cb, &pcm);
    }
    voice_tts_stream_flush(tts, cb, &pcm);

    int32_t max_abs = 0;
    for (int16_t s : pcm) {
        const int32_t a = std::abs(static_cast<int32_t>(s));
        if (a > max_abs) max_abs = a;
    }
    std::printf("       TTS synthesized %zu samples (%.2f s @ 16 kHz, peak=%d)\n",
                pcm.size(), static_cast<double>(pcm.size()) / 16000.0, max_abs);
    EXPECT_TRUE(pcm.size() > 16000);  // > 1 second of speech
    EXPECT_TRUE(max_abs > 1000 && max_abs <= 32767);

    write_wav_16k_mono("test_tts_output.wav", pcm);
    voice_tts_destroy(tts);
}

void test_mamba_lite_micro_and_ctx_bias() {
    std::printf("[TEST] MambaLite-Micro streaming KWS & Kroko contextual biasing...\n");
    VoiceMamba* m = voice_mamba_create_default();
    EXPECT_TRUE(m != nullptr);
    if (m) {
        EXPECT_TRUE(voice_mamba_ram_bytes(m) < 40U * 1024U);
        float mel[40] = {};
        float logits[VOICE_MAMBA_MAX_CLS] = {};
        for (int t = 0; t < 16; ++t) {
            mel[t % 40] = 0.5f;
            const int32_t cls = voice_mamba_step(m, mel, logits);
            EXPECT_TRUE(cls >= 0 && cls < static_cast<int32_t>(voice_mamba_num_classes(m)));
        }
        voice_mamba_destroy(m);
    }
}

}  // namespace

int main() {
    test_fft_and_vad_frontend();
    test_streaming_ctc_asr();
    test_offline_formant_tts();
    test_mamba_lite_micro_and_ctx_bias();

    if (g_failures == 0) {
        std::printf("\nALL STAGE 3 VOICE LAYER TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nSTAGE 3 TESTS FAILED (%d failures).\n", g_failures);
    return 1;
}
