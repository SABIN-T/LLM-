#include "emotion_behavior.hpp"
#include "hdc_memory_store.hpp"
#include "on_device_learner.hpp"
#include "student_analyzer.hpp"
#include "tiny_llm.h"
#include "voice_asr.h"
#include "voice_frontend.h"
#include "voice_i2s.h"
#include "voice_mamba.h"
#include "voice_tts.h"
#include "voice_wakeword.h"
#include "weak_topic_tracker.hpp"
#include "web_ui.hpp"

#include "esp_heap_caps.h"
#include "esp_littlefs.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static const char* TAG = "ESP32S3_AI";

/* ============================================================================
 * Dual-Core Architecture:
 *   Core 0: I2S Mic RX -> Mel/VAD -> Streaming INT8 CTC ASR -> HDC Query ->
 *           Streaming Formant TTS -> I2S Speaker TX (+ UART CLI)
 *   Core 1: Dedicated TinyLLM Inference Engine (Batched Prefill + PIE SIMD)
 * ============================================================================ */

struct TokenMsg {
    char piece[32];
    bool is_end;
};

struct LlmJob {
    char prompt[1024];
    TinyLlmGenParams params;
    char answer[512];
    TinyLlmStats stats;
    bool ok;
    bool stream_to_tts;
    QueueHandle_t token_queue;   /* Optional live token queue to Core 0 TTS */
    SemaphoreHandle_t done_sem;
};

static hdc::HdcMemoryStore* g_store       = nullptr;
static TinyLlmHandle*       g_llm         = nullptr;
static VoiceFrontend*       g_frontend    = nullptr;
static VoiceAsr*            g_asr         = nullptr;
static VoiceTts*            g_tts         = nullptr;
static VoiceWakeWord*       g_wake        = nullptr;
static VoiceMamba*          g_mamba_kws   = nullptr;
static QueueHandle_t        g_llm_queue   = nullptr;
static SemaphoreHandle_t    g_rag_mutex   = nullptr;
static webui::FollowUpMemory   g_followup;
static webui::WeakTopicTracker g_weak_tracker;
static webui::DialogueContextState g_dialogue_ctx;
static hdc::EpisodicContextHv g_ctx_hv;
static odl::OnDeviceLearner   g_learner;
static volatile bool        g_voice_en    = false;
static bool                 g_i2s_ready   = false;
static volatile bool        g_barge_in_abort  = false;
static volatile bool        g_duplex_barge_in = true;
static std::string          g_study_level     = "degree";
static std::string          g_persona_prefix  = "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.";

static void pin_active_persona_prompt() {
    if (g_llm) {
        tiny_llm_pin_system_prompt(g_llm, g_persona_prefix.c_str(), 0U);
    }
}

static void trigger_barge_in_interrupt() {
    g_barge_in_abort = true;
    if (g_tts) {
        voice_tts_request_abort(g_tts);
    }
}

static std::string format_persona_prefix(const std::string& level) {
    if (level == "student") {
        return "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Student.";
    }
    if (level == "phd") {
        return "You are Vana, a wise and rigorous Physics study mentor. Speak clearly and naturally without markdown. Level: PhD.";
    }
    if (level == "professor") {
        return "You are Vana, a wise and authoritative Physics professor. Speak clearly and naturally without markdown. Level: Professor.";
    }
    return "You are Vana, a wise and friendly Physics study mentor. Speak clearly and naturally without markdown. Level: Degree.";
}

static VoicePersonaId map_voice_persona(const std::string& name) {
    const std::string n = webui::to_lower_copy(name);
    if (n == "coach") return VOICE_PERSONA_NATF_COACH;
    if (n == "gentle") return VOICE_PERSONA_NATF_GENTLE;
    if (n == "professor" || n == "prof") return VOICE_PERSONA_NATM_PROF;
    return VOICE_PERSONA_NATF_MENTOR;
}

/* Difficulty-aware recurrent loop routing: 1 loop (6L, ~2x faster) for quick lookups,
 * 2 loops (9L) for normal concepts, 3 loops (12L) for derivations/why/compare queries. */
static uint32_t select_adaptive_think_loops(const std::string& q) {
    const std::string low = webui::to_lower_copy(q);
    if (low.find("derive") != std::string::npos || low.find("prove") != std::string::npos ||
        low.find("compare") != std::string::npos || low.find("paradox") != std::string::npos ||
        low.find("step by step") != std::string::npos || low.find("why ") != std::string::npos) {
        return 3U;
    }
    size_t words = 1U;
    for (char c : low) {
        if (c == ' ') ++words;
    }
    if (words <= 7U && low.find("explain") == std::string::npos && low.find("how ") == std::string::npos) {
        return 1U;
    }
    return 2U;
}

static odl::AgentClass map_agent_name_to_class(const std::string& name) {
    const std::string n = webui::to_lower_copy(name);
    if (n.find("daily") != std::string::npos || n.find("friend") != std::string::npos) return odl::AgentClass::DailyFriend;
    if (n.find("syllabus") != std::string::npos || n.find("strategist") != std::string::npos) return odl::AgentClass::SyllabusStrategist;
    if (n.find("problem") != std::string::npos || n.find("what-if") != std::string::npos) return odl::AgentClass::ProblemWhatIf;
    if (n.find("visual") != std::string::npos || n.find("diagram") != std::string::npos) return odl::AgentClass::VisualDiagram;
    if (n.find("direct") != std::string::npos || n.find("page") != std::string::npos) return odl::AgentClass::DirectLookup;
    return odl::AgentClass::TopicMentor;
}

static void sync_asr_context_from_text(const std::string& text) {
    if (!g_asr) return;
    std::string word;
    for (char ch : text) {
        if (std::isalpha(static_cast<unsigned char>(ch))) {
            word.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        } else {
            if (word.size() >= 6) voice_asr_add_context_word(g_asr, word.c_str());
            word.clear();
        }
    }
    if (word.size() >= 6) voice_asr_add_context_word(g_asr, word.c_str());
}

static void sync_all_asr_context() {
    if (!g_asr || !g_store) return;
    voice_asr_clear_context(g_asr);
    for (const auto& f : g_store->list_facts()) {
        sync_asr_context_from_text(f.text);
    }
}

static void tts_pcm_to_i2s(const int16_t* samples, size_t n_samples, void* user_ctx) {
    if (g_barge_in_abort || (g_tts && voice_tts_was_aborted(g_tts))) {
        return;
    }
    int64_t* first_audio_us = static_cast<int64_t*>(user_ctx);
    if (first_audio_us && *first_audio_us == 0) {
        *first_audio_us = esp_timer_get_time();
    }
    if (g_i2s_ready) {
        voice_i2s_write_spk(samples, n_samples, 200);
        if (g_duplex_barge_in && g_frontend && n_samples > 0) {
            float spk_e = 0.0f;
            for (size_t i = 0; i < n_samples; ++i) {
                const float x = static_cast<float>(samples[i]) * (1.0f / 32768.0f);
                spk_e += x * x;
            }
            const float spk_db = 10.0f * std::log10(spk_e / static_cast<float>(n_samples) + 1e-10f);
            int16_t probe[VOICE_FRAME_HOP_SAMPLES];
            if (voice_i2s_read_mic(probe, VOICE_FRAME_HOP_SAMPLES, 0) == VOICE_FRAME_HOP_SAMPLES) {
                if (voice_frontend_check_barge_in(g_frontend, probe, spk_db)) {
                    trigger_barge_in_interrupt();
                }
            }
        }
    }
}

/* ---------- Core 1: Dedicated TinyLLM Worker ---------- */

static bool llm_token_callback(const char* piece, int32_t /*token_id*/, void* user_ctx) {
    if (g_barge_in_abort) return false;
    auto* job = static_cast<LlmJob*>(user_ctx);
    if (piece && piece[0] != '\0') {
        std::fputs(piece, stdout);
        std::fflush(stdout);
        if (job->stream_to_tts && job->token_queue) {
            TokenMsg msg{};
            std::strncpy(msg.piece, piece, sizeof(msg.piece) - 1);
            msg.is_end = false;
            xQueueSend(job->token_queue, &msg, pdMS_TO_TICKS(500));
        }
    }
    return true;
}

static void llm_worker_task_core1(void* /*arg*/) {
    ESP_LOGI(TAG, "TinyLLM worker pinned on Core %d", xPortGetCoreID());
    LlmJob* job = nullptr;
    while (true) {
        if (xQueueReceive(g_llm_queue, &job, portMAX_DELAY) == pdTRUE && job != nullptr) {
            job->ok = tiny_llm_generate(
                g_llm,
                job->prompt,
                &job->params,
                llm_token_callback,
                job,
                job->answer,
                sizeof(job->answer),
                &job->stats);

            if (job->stream_to_tts && job->token_queue) {
                TokenMsg end_msg{};
                end_msg.is_end = true;
                xQueueSend(job->token_queue, &end_msg, portMAX_DELAY);
            }
            xSemaphoreGive(job->done_sem);
        }
    }
}

/* Dispatch a question through HDC Memory -> Core 1 LLM -> optional Core 0 streaming TTS */
static webui::WebAskResponse run_rag_pipeline(const std::string& question,
                                              bool speak_reply,
                                              int64_t eos_timestamp_us,
                                              const std::string& requested_tone = "auto") {
    webui::WebAskResponse resp{};
    if (!g_store) return resp;
    if (g_rag_mutex) xSemaphoreTake(g_rag_mutex, portMAX_DELAY);

    g_barge_in_abort = false;
    if (g_tts) voice_tts_clear_abort(g_tts);

    webui::ToneProfile tone = webui::route_specialist_agent(question, requested_tone, false);

    /* Layer 4 Security: Student Safety & Prompt-Injection Guard (< 0.1 ms) */
    const std::string safety_reply = webui::check_student_safety(question, tone);
    if (!safety_reply.empty()) {
        resp.tone   = tone.name;
        resp.answer = safety_reply;
        resp.ok     = true;
        std::printf("\nAssistant (%s): %s\n", tone.name, resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_tts_set_prosody(g_tts, tone.tts_pitch, tone.tts_speed);
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }

    const std::string safe_question = webui::sanitize_prompt_injection(question);

    /* Learned adaptive agent hint (FQT + Tin-Tin + ProtoNet, < 6 KB RAM).
     * Never overrides explicit user mode or safety guard! */
    hdc::Hypervector2048 q_hv_raw;
    g_store->encoder().encode(safe_question, q_hv_raw);
    if (requested_tone == "auto") {
        const auto lpred = g_learner.predict(q_hv_raw);
        if (lpred.confidence >= 0.72f && lpred.agent != odl::AgentClass::DirectLookup) {
            tone.name = odl::agent_class_name(lpred.agent);
        }
    }

    /* Fast stateful conversational chat path (< 1 ms): keeps Daily Friend Agent sticky across
     * back-and-forth answers ("How is your day?" -> "good") without wrongly switching to textbook search! */
    const std::string chat_reply = webui::try_conversational_reply(safe_question, tone, &g_dialogue_ctx);
    resp.tone = tone.name;
    if (g_tts) {
        voice_tts_set_prosody(g_tts, tone.tts_pitch, tone.tts_speed);
    }
    if (!chat_reply.empty()) {
        resp.answer = chat_reply;
        resp.ok     = true;
        std::printf("\nAssistant (%s): %s\n", tone.name, resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }

    /* User transitioned to a real study query -> hand off dialogue state cleanly to the routed study agent */
    g_dialogue_ctx.mark_study_turn(tone.name);

    /* General Arithmetic & Everyday Math Solver (+, -, *, /, ^, %, sqrt — 0 KB PSRAM, < 1 ms) */
    const std::string math_reply = webui::try_solve_general_math(safe_question);
    if (!math_reply.empty()) {
        resp.tone   = "Problem & What-If Agent";
        resp.answer = math_reply;
        resp.ok     = true;
        g_followup.record_turn(question, resp.answer);
        std::printf("\nAssistant (%s): %s\n", resp.tone.c_str(), resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }

    /* Instant Chat Learning on ESP32-S3: "Learn: <fact>" or "Remember: <fact>" persists straight to LittleFS! */
    const std::string q_low_chk = webui::to_lower_copy(question);
    size_t learn_offset = 0;
    if (q_low_chk.rfind("learn:", 0) == 0) learn_offset = 6;
    else if (q_low_chk.rfind("remember:", 0) == 0) learn_offset = 9;
    if (learn_offset > 0 && question.size() > learn_offset + 5) {
        std::string body = question.substr(learn_offset);
        while (!body.empty() && body.front() == ' ') body.erase(0, 1);
        if (webui::contains_sensitive_pii(body)) {
            resp.tone   = "Under-20 Privacy Guard";
            resp.answer = "For your privacy and safety, I will not save personal details like phone numbers, home addresses, ID numbers, OTPs, or bank details.";
            resp.ok     = true;
            std::printf("\nAssistant (%s): %s\n", resp.tone.c_str(), resp.answer.c_str());
            if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
            return resp;
        }
        char fid[32];
        std::snprintf(fid, sizeof(fid), "note_%u", static_cast<unsigned>(esp_timer_get_time() & 0xFFFFU));
        g_store->add_fact(fid, body);
        resp.answer = "Saved in memory as [" + std::string(fid) + "]: " + body;
        resp.ok     = true;
        std::printf("\nAssistant (%s): %s\n", tone.name, resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }

    /* Observe struggle/mastery cues & handle Weak-Topic Spaced-Repetition queries */
    g_weak_tracker.observe_interaction(question, g_followup.last_topic());
    const std::string weak_reply = g_weak_tracker.try_weak_topic_reply(question, g_followup.last_topic());
    if (!weak_reply.empty()) {
        resp.answer = weak_reply;
        resp.ok     = true;
        std::printf("\nAssistant (%s):\n%s\n", tone.name, resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }

    /* Check direct conversation-memory follow-ups first ("what did I ask?", "explain simpler", "short version") */
    const std::string mem_followup = g_followup.try_memory_followup(question);
    if (!mem_followup.empty()) {
        resp.answer = mem_followup;
        resp.ok     = true;
        std::printf("\nAssistant (%s):\n%s\n", tone.name, resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }

    /* Resolve follow-up pronouns ("What is its unit?") using recent study topic */
    const std::string resolved_q = g_followup.resolve_and_update(question);

    /* VSA Knowledge Graph analogy query ("analogy a b c" or "a is to b as c is to") */
    {
        const std::string rq_low = webui::to_lower_copy(resolved_q);
        std::istringstream aiss(rq_low);
        std::string first_tok;
        aiss >> first_tok;
        if (first_tok == "analogy") {
            std::string aa, bb, cc;
            if (aiss >> aa >> bb >> cc) {
                const auto va = g_store->knowledge_graph().solve_analogy(aa, bb, cc, g_store->encoder());
                if (va.found) {
                    resp.tone = "VSA Knowledge Graph";
                    resp.answer = va.answer;
                    resp.ok = true;
                    if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
                    return resp;
                }
            }
        }
    }

    /* Fast on-device 2-Pass Direct Lookup (Chemistry/Biology Logic, Page Number, Agent Mesh, AI PDF Notes, Book Meta, Syllabus) */
    const auto all_facts_snap = g_store->list_facts();
    std::string direct_study_reply = webui::try_chem_bio_answer(resolved_q, all_facts_snap);
    if (direct_study_reply.empty()) {
        direct_study_reply = webui::try_page_location_answer(resolved_q, all_facts_snap);
    }
    if (direct_study_reply.empty()) {
        direct_study_reply = webui::try_agent_mesh_answer(resolved_q, all_facts_snap);
    }
    if (direct_study_reply.empty()) {
        direct_study_reply = webui::try_ai_notes_answer(resolved_q, all_facts_snap);
    }
    if (direct_study_reply.empty()) {
        direct_study_reply = webui::try_book_meta_answer(resolved_q, all_facts_snap, tone);
    }
    if (direct_study_reply.empty()) {
        direct_study_reply = webui::try_syllabus_answer(resolved_q, all_facts_snap, tone);
    }
    if (!direct_study_reply.empty()) {
        resp.answer = direct_study_reply;
        resp.ok     = true;
        g_followup.record_turn(question, resp.answer);
        std::printf("\nAssistant (%s):\n%s\n", tone.name, resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }

    const int64_t r0 = esp_timer_get_time();
    const auto hits = g_store->query_smart_with_context(
        resolved_q, 3, g_ctx_hv.has_context() ? &g_ctx_hv.vector() : nullptr);
    const int64_t r1 = esp_timer_get_time();
    const float bloom_cov = g_store->query_coverage(resolved_q);
    g_ctx_hv.update(q_hv_raw);

    resp.retrieved_facts = hits;
    resp.retrieval_us    = (r1 - r0);

    /* Bloom-filter Out-of-Knowledge check + VSA multi-hop chain enrichment */
    if (bloom_cov < 0.05f && (hits.empty() || hits[0].similarity < 0.14f)) {
        const auto mhop = g_store->knowledge_graph().multi_hop_reason(resolved_q, 2);
        if (mhop.found) {
            resp.tone   = "VSA Knowledge Graph";
            resp.answer = mhop.answer;
            resp.ok     = true;
            g_followup.record_turn(question, resp.answer);
            if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
            return resp;
        }
    }

    /* Check structured "What if..." causal science reasoning or step-by-step numerical micro-solver */
    std::string analytic_reply = webui::try_what_if_answer(resolved_q, hits, tone);
    if (analytic_reply.empty()) {
        analytic_reply = webui::try_solve_numerical_problem(resolved_q, tone);
    }
    if (!analytic_reply.empty()) {
        resp.answer = analytic_reply;
        resp.ok     = true;
        g_followup.record_turn(question, resp.answer);
        std::printf("\nAssistant (%s):\n%s\n", tone.name, resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }
    std::printf("\n[HDC retrieved %u facts in %lld us | Behavior: %s]\n",
                static_cast<unsigned>(hits.size()),
                static_cast<long long>(resp.retrieval_us),
                tone.name);

    const char* fact_ptrs[3] = {nullptr, nullptr, nullptr};
    std::string safe_facts[3];
    size_t n_facts = 0;
    for (const auto& h : hits) {
        if (n_facts < 3) {
            std::printf("  * [%s] (sim=%.2f) %s\n", h.id.c_str(), h.similarity, h.text.c_str());
            safe_facts[n_facts] = webui::sanitize_prompt_injection(h.text);
            fact_ptrs[n_facts]  = safe_facts[n_facts].c_str();
            ++n_facts;
        }
    }

    if (!g_llm || !g_llm_queue) {
        std::printf("[LLM not loaded] Running 4-perspective deliberative grounded reasoning.\n");
        resp.answer = webui::synthesize_multi_perspective(resolved_q, hits, tone);
        resp.ok = true;
        g_followup.record_turn(question, resp.answer);
        std::printf("Assistant (%s): %s\n", tone.name, resp.answer.c_str());
        if (speak_reply && g_tts) {
            voice_i2s_set_mic_muted(true);
            voice_tts_synthesize(g_tts, resp.answer.c_str(), tts_pcm_to_i2s, nullptr);
            voice_i2s_set_mic_muted(false);
        }
        if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
        return resp;
    }

    static LlmJob job;
    /* Include recent conversation context alongside top HDC facts for coherent multi-turn generation */
    std::string prompt_q = resolved_q;
    if (!g_followup.last_topic().empty() &&
        webui::to_lower_copy(prompt_q).find(g_followup.last_topic()) == std::string::npos) {
        prompt_q += " (Recent topic: " + g_followup.last_topic() + ")";
    }
    tiny_llm_build_persona_rag_prompt(g_persona_prefix.c_str(), fact_ptrs, n_facts, prompt_q.c_str(), job.prompt, sizeof(job.prompt));
    job.params        = tiny_llm_default_gen_params();
    /* Adaptive sampling: strict low temp (0.15) for formulas/focused exam queries, warm generative (0.42) for teaching */
    if (tone.tone == webui::BehaviorTone::Focused) {
        job.params.temperature = 0.15f;
        job.params.top_p       = 0.85f;
    } else {
        job.params.temperature = 0.42f;
        job.params.top_p       = 0.90f;
    }
    job.params.repetition_penalty = 1.15f;
    job.params.max_new_tokens     = 80;
    job.params.think_loops_override = select_adaptive_think_loops(resolved_q);
    job.params.seed               = static_cast<uint32_t>(esp_timer_get_time() & 0xFFFFFFFFU) | 1U;
    job.stream_to_tts = speak_reply && (g_tts != nullptr);
    job.done_sem      = xSemaphoreCreateBinary();
    job.token_queue   = job.stream_to_tts ? xQueueCreate(16, sizeof(TokenMsg)) : nullptr;

    std::printf("Assistant: ");
    std::fflush(stdout);

    LlmJob* ptr = &job;
    xQueueSend(g_llm_queue, &ptr, portMAX_DELAY);

    int64_t first_audio_us = 0;
    if (job.stream_to_tts && job.token_queue) {
        if (!g_duplex_barge_in) voice_i2s_set_mic_muted(true);
        voice_tts_stream_reset(g_tts);
        TokenMsg msg{};
        while (xQueueReceive(job.token_queue, &msg, portMAX_DELAY) == pdTRUE) {
            if (msg.is_end) break;
            if (!g_barge_in_abort) {
                voice_tts_stream_push(g_tts, msg.piece, tts_pcm_to_i2s, &first_audio_us);
            }
        }
        if (!g_barge_in_abort) {
            voice_tts_stream_flush(g_tts, tts_pcm_to_i2s, &first_audio_us);
        }
        if (!g_duplex_barge_in) voice_i2s_set_mic_muted(false);
    }

    xSemaphoreTake(job.done_sem, portMAX_DELAY);
    vSemaphoreDelete(job.done_sem);
    if (job.token_queue) vQueueDelete(job.token_queue);

    resp.ok           = job.ok;
    resp.answer       = job.answer;
    resp.ttft_ms      = job.stats.ttft_ms;
    resp.decode_tok_s = job.stats.decode_tok_per_sec;
    if (resp.ok && !resp.answer.empty()) {
        g_followup.record_turn(question, resp.answer);
    }

    std::printf("\n[TTFT: %.0f ms | Decode: %.2f tok/s | Tokens: %u",
                job.stats.ttft_ms, job.stats.decode_tok_per_sec,
                static_cast<unsigned>(job.stats.generated_tokens));
    if (eos_timestamp_us > 0 && first_audio_us > eos_timestamp_us) {
        std::printf(" | End-of-Speech->Voice: %.0f ms",
                    static_cast<double>(first_audio_us - eos_timestamp_us) * 0.001);
    }
    std::printf("]\n");
    if (g_rag_mutex) xSemaphoreGive(g_rag_mutex);
    return resp;
}

/* ---------- Core 0: Real-Time Voice Pipeline (I2S RX -> VAD -> Streaming ASR) ---------- */

static void voice_pipeline_task_core0(void* /*arg*/) {
    ESP_LOGI(TAG, "Voice audio task pinned on Core %d", xPortGetCoreID());
    int16_t hop_pcm[VOICE_FRAME_HOP_SAMPLES];
    float   mel40[VOICE_NUM_MEL_BINS];
    char    transcript[256];

    while (true) {
        if (!g_voice_en || !g_i2s_ready || !g_frontend || !g_asr) {
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }

        if (voice_i2s_read_mic(hop_pcm, VOICE_FRAME_HOP_SAMPLES, 100) != VOICE_FRAME_HOP_SAMPLES) {
            continue;
        }

        const VoiceVadState vst = voice_frontend_process_hop(g_frontend, hop_pcm, mel40);
        const bool speech_now = (vst == VAD_SPEECH_START || vst == VAD_SPEECH_ACTIVE);
        const int64_t now_us = esp_timer_get_time();

        /* Offline Wake-Word Gate (ESP-SR WakeNet9 or lightweight Mel template + 10s follow-up window) */
        if (g_wake) {
            const bool was_enrolling = voice_wake_is_enrolling(g_wake);
            const bool triggered = voice_wake_feed(g_wake, hop_pcm, VOICE_FRAME_HOP_SAMPLES, mel40, speech_now);
            if (was_enrolling && !voice_wake_is_enrolling(g_wake) && voice_wake_has_template(g_wake)) {
                std::printf("\n[Wake Word]: Custom wake phrase enrolled and active.\n");
            }
            if (triggered) {
                voice_wake_open_window(g_wake, now_us, 10LL * 1000000LL);
                std::printf("\n[Wake Word]: Listening...\n");
                voice_asr_reset(g_asr);
            }
        }

        if (g_mamba_kws) {
            float kws_logits[VOICE_MAMBA_MAX_CLS] = {};
            const int32_t kws_cls = voice_mamba_step(g_mamba_kws, mel40, kws_logits);
            (void)kws_cls;
        }
        if (vst == VAD_SPEECH_START) {
            voice_asr_reset(g_asr);
            voice_asr_feed_frame(g_asr, mel40);
        } else if (vst == VAD_SPEECH_ACTIVE) {
            voice_asr_feed_frame(g_asr, mel40);
        } else if (vst == VAD_SPEECH_END) {
            const int64_t eos_us = esp_timer_get_time();
            const size_t tlen = voice_asr_finalize(g_asr, transcript, sizeof(transcript));
            if (tlen >= 3) {
                std::string q(transcript);
                const bool awake = !g_wake || voice_wake_is_awake(g_wake, eos_us);
                const char* stripped = voice_wake_strip_text_trigger(transcript);
                if (stripped) {
                    q = stripped;
                    if (g_wake) voice_wake_open_window(g_wake, eos_us, 10LL * 1000000LL);
                } else if (!awake) {
                    /* Ignore background speech when wake-word gate is active and sleeping */
                    voice_frontend_reset_vad(g_frontend);
                    continue;
                }
                if (q.size() >= 2) {
                    std::printf("\n[Voice Heard]: \"%s\"\n", q.c_str());
                    run_rag_pipeline(q, /*speak_reply=*/true, eos_us);
                    /* Keep a 10-second conversational follow-up window open after replying */
                    if (g_wake && voice_wake_is_enabled(g_wake)) {
                        voice_wake_open_window(g_wake, esp_timer_get_time(), 10LL * 1000000LL);
                    }
                }
                voice_frontend_reset_vad(g_frontend);
            }
        }
    }
}

/* ---------- LittleFS & Diagnostics ---------- */

static bool mount_littlefs() {
    esp_vfs_littlefs_conf_t conf = {};
    conf.base_path = "/littlefs";
    conf.partition_label = "memory";
    conf.format_if_mount_failed = true;
    const esp_err_t ret = esp_vfs_littlefs_register(&conf);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "LittleFS mount failed: %s", esp_err_to_name(ret));
        return false;
    }
    return true;
}

static void print_help() {
    std::printf(
        "\n=== ESP32-S3 Offline Talking AI Assistant (Stages 1 + 2 + 3) ===\n"
        "Commands:\n"
        "  add <id> <text>       Add or update a fact in HDC memory\n"
        "  del <id>              Delete a fact by ID\n"
        "  query <k> <question>  Top-k HDC Hamming retrieval only\n"
        "  ask <question>        RAG (HDC -> Core-1 TinyLLM -> live text + TTS speech)\n"
        "  say <text>            Speak arbitrary text via offline Formant TTS\n"
        "  voice <on|off>        Enable/disable live I2S mic + streaming ASR\n"
        "  wake <on|off>         Enable/disable offline wake-word gate ('Hey Buddy')\n"
        "  wake_enroll           Record a custom 1s offline wake phrase via mic\n"
        "  pin <newpin|off>      Update or disable the Web UI Student Lock PIN (default: 2026)\n"
        "  kg <topic>            Query VSA Knowledge Graph multi-hop reasoning chain\n"
        "  analogy <a> <b> <c>   Solve VSA vector analogy (A : B :: C : ?)\n"
        "  learn_stats           Show FQT/Tin-Tin/ProtoNet & ZO-SGD on-device learning stats\n"
        "  feedback <good|bad> [agent]  Teach adaptive agent router online\n"
        "  fedavg                Export privacy-preserving classroom FedAvg weights JSON\n"
        "  weak                  List spaced-repetition weak topics needing revision\n"
        "  list                  List all stored facts\n"
        "  stats                 Print PSRAM/SRAM/WAL/LLM/Voice memory stats\n"
        "  compact               Compact LittleFS WAL file\n"
        "  bench <n>             Benchmark HDC memory layer for <n> facts\n"
        "  llm_bench             Benchmark Core-1 TinyLLM prefill + decode speed\n"
        "  clear                 Erase all stored facts\n"
        "  help                  Show this menu\n\n");
}

static void print_stats() {
    const auto st = g_store->stats();
    const size_t free_psram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    const size_t free_sram  = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    const size_t llm_psram  = g_llm ? tiny_llm_psram_bytes(g_llm) : 0;
    const size_t asr_psram  = g_asr ? voice_asr_ram_bytes(g_asr) : 0;
    const size_t wake_ram   = g_wake ? voice_wake_ram_bytes(g_wake) : 0;

    const auto lst = g_learner.stats();
    const size_t mamba_ram = g_mamba_kws ? voice_mamba_ram_bytes(g_mamba_kws) : 0U;
    std::printf(
        "--- System Memory & Status ---\n"
        "  HDC Active facts : %u / %u (PSRAM: %.2f KB, WAL: %u B | KG triples: %u)\n"
        "  TinyLLM (Core 1) : %s (PSRAM: %.2f MB | ZO steps: %u)\n"
        "  Voice ASR (Core0): %s (PSRAM: %.1f KB | Mic: %s | Wake: %s %.1f KB | Mamba: %.1f KB)\n"
        "  On-Device Learn  : FQT+TinTin+ProtoNet (%.1f KB | updates=%u | skips=%u | fedavg=%u)\n"
        "  Weak Topics Track: %u topic(s) flagged for revision\n"
        "  Offline TTS      : %s (I2S ready: %s)\n"
        "  Security Layers  : WPA2-PSK AP | PIN Lock: %s | LittleFS WAL: AES-256-CTR | Safety Guard: ON\n"
        "  Free PSRAM       : %.2f MB\n"
        "  Free Internal RAM: %.2f KB\n",
        static_cast<unsigned>(st.active_facts), static_cast<unsigned>(st.capacity_facts),
        static_cast<double>(st.total_ram_bytes) / 1024.0, static_cast<unsigned>(st.wal_file_bytes),
        static_cast<unsigned>(g_store->knowledge_graph().triple_count()),
        g_llm ? "LOADED" : "NOT FLASHED (0x4F0000)",
        static_cast<double>(llm_psram) / (1024.0 * 1024.0),
        static_cast<unsigned>(g_llm ? tiny_llm_zo_step_count(g_llm) : 0U),
        g_asr ? "LOADED" : "NOT FLASHED (0x310000)",
        static_cast<double>(asr_psram) / 1024.0,
        g_voice_en ? "ON" : "OFF",
        (g_wake && voice_wake_is_enabled(g_wake)) ? "ON" : "OFF",
        static_cast<double>(wake_ram) / 1024.0,
        static_cast<double>(mamba_ram) / 1024.0,
        static_cast<double>(lst.ram_bytes) / 1024.0,
        static_cast<unsigned>(lst.total_updates),
        static_cast<unsigned>(lst.sparse_skips),
        static_cast<unsigned>(lst.fedavg_rounds),
        static_cast<unsigned>(g_weak_tracker.weak_count()),
        g_tts ? "READY" : "OFF", g_i2s_ready ? "YES" : "NO",
        webui::is_pin_enabled() ? "ON" : "OFF",
        static_cast<double>(free_psram) / (1024.0 * 1024.0),
        static_cast<double>(free_sram) / 1024.0);
}

static void run_hdc_benchmark(size_t n_facts) {
    if (n_facts == 0 || n_facts > 2000) n_facts = 1000;
    hdc::StoreConfig cfg;
    cfg.max_facts = n_facts;
    cfg.wal_path = "";
    hdc::HdcMemoryStore bench_store(cfg);
    if (!bench_store.init()) return;

    const int64_t t0 = esp_timer_get_time();
    for (size_t i = 0; i < n_facts; ++i) {
        bench_store.add_fact("f" + std::to_string(i),
                             "Sensor node " + std::to_string(i) + " in room " +
                                 std::to_string(i % 25) + " reports temperature metrics.");
    }
    const int64_t t1 = esp_timer_get_time();
    bench_store.add_fact("target", "The ground state energy of hydrogen is -13.6 eV.");

    constexpr int kQueries = 50;
    const int64_t q0 = esp_timer_get_time();
    std::vector<hdc::QueryResult> last_res;
    for (int i = 0; i < kQueries; ++i) {
        last_res = bench_store.query("What is the ground state enrgy of hydrogen?", 3);
    }
    const int64_t q1 = esp_timer_get_time();

    std::printf(
        "--- HDC Benchmark (%u facts) ---\n"
        "  Avg encode+add : %.1f us/fact\n"
        "  Avg query(k=3) : %.2f ms\n"
        "  Top-1 hit      : [%s] dist=%u sim=%.3f\n",
        static_cast<unsigned>(n_facts),
        static_cast<double>(t1 - t0) / static_cast<double>(n_facts),
        (static_cast<double>(q1 - q0) / static_cast<double>(kQueries)) / 1000.0,
        last_res.empty() ? "NONE" : last_res[0].id.c_str(),
        last_res.empty() ? 2048U : static_cast<unsigned>(last_res[0].hamming_distance),
        last_res.empty() ? -1.0f : last_res[0].similarity);
}

extern "C" void app_main(void) {
    ESP_LOGI(TAG, "Booting ESP32-S3 Offline Talking AI Assistant (Stages 1 + 2 + 3)");

    if (!mount_littlefs()) return;

    /* Stage 1: HDC Memory Store */
    hdc::StoreConfig scfg;
    scfg.max_facts = 2000;
    scfg.wal_path  = "/littlefs/facts.wal";
    static hdc::HdcMemoryStore store(scfg);
    if (!store.init()) {
        ESP_LOGE(TAG, "HdcMemoryStore init failed!");
        return;
    }
    g_store = &store;
    g_rag_mutex = xSemaphoreCreateMutex();
    g_weak_tracker.init("/littlefs/weak_topics.txt");
    g_learner.init("/littlefs/agent_learner.bin");
    g_mamba_kws = voice_mamba_create_default();

    /* Stage 2: TinyLLM on Core 1 */
    TinyLlmConfig llm_cfg = tiny_llm_default_config();
    if (tiny_llm_init(&g_llm, &llm_cfg)) {
        pin_active_persona_prompt();
        g_llm_queue = xQueueCreate(2, sizeof(LlmJob*));
        xTaskCreatePinnedToCore(llm_worker_task_core1, "llm_core1", 12288, nullptr, 5, nullptr, 1);
    } else {
        ESP_LOGW(TAG, "TinyLLM partition empty — flash model_11m_q4.tllm to 0x4F0000.");
    }

    /* Stage 3: Voice I/O on Core 0 */
    g_frontend = voice_frontend_create();
    g_wake     = voice_wake_create();
    VoiceTtsConfig tcfg = voice_tts_default_config();
    g_tts = voice_tts_create(&tcfg);

    VoiceI2sPins pins = voice_i2s_default_pins();
    g_i2s_ready = voice_i2s_init(&pins);

    VoiceAsrConfig acfg{};
    acfg.partition_label = VOICE_MODEL_PARTITION;
    if (voice_asr_init(&g_asr, &acfg)) {
        g_voice_en = g_i2s_ready;
        sync_all_asr_context();
        xTaskCreatePinnedToCore(voice_pipeline_task_core0, "voice_core0", 10240, nullptr, 6, nullptr, 0);
    } else {
        ESP_LOGW(TAG, "ASR partition empty — flash asr_int8.vmod to 0x310000 (TTS & CLI still active).");
    }

    /* Web Chat UI (Core 0 Wi-Fi SoftAP at http://192.168.4.1 — 0 bytes PSRAM!) */
    webui::WebUiConfig wcfg;
    webui::WebUiHandlers whandlers;
    whandlers.on_ask = [](const std::string& q, bool speak, const std::string& tone) {
        return run_rag_pipeline(q, speak && g_i2s_ready, esp_timer_get_time(), tone);
    };
    whandlers.on_stats = []() {
        webui::WebSystemStats s{};
        const auto hst  = g_store ? g_store->stats() : hdc::MemoryStats{};
        s.active_facts  = hst.active_facts;
        s.hdc_ram_kb    = hst.total_ram_bytes / 1024U;
        s.wal_bytes     = hst.wal_file_bytes;
        s.free_psram_mb = static_cast<float>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) / (1024.0f * 1024.0f);
        s.free_sram_kb  = static_cast<float>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)) / 1024.0f;
        s.llm_loaded    = (g_llm != nullptr);
        s.llm_psram_mb  = g_llm ? static_cast<float>(tiny_llm_psram_bytes(g_llm)) / (1024.0f * 1024.0f) : 0.0f;
        s.asr_loaded    = (g_asr != nullptr);
        s.asr_ram_kb    = g_asr ? (voice_asr_ram_bytes(g_asr) / 1024U) : 0U;
        return s;
    };
    whandlers.on_feedback = [](const std::string& q, const std::string& agent, bool pos) {
        if (!g_store) return false;
        hdc::Hypervector2048 hv;
        g_store->encoder().encode(q, hv);
        const bool ok = g_learner.observe_feedback(hv, map_agent_name_to_class(agent), pos);
        if (g_llm && pos && q.size() >= 6) {
            float ld = 0.0f;
            (void)tiny_llm_zo_adapt_step(g_llm, q.c_str(), " ", 2e-3f, 1e-2f, &ld);
        }
        return ok;
    };
    whandlers.on_learning_stats = []() {
        const auto lst = g_learner.stats();
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "{\"total_updates\":%u,\"sparse_skips\":%u,\"fedavg_rounds\":%u,"
                      "\"ram_bytes\":%u,\"kg_triples\":%u,\"zo_steps\":%u,\"mamba_ram_bytes\":%u}",
                      static_cast<unsigned>(lst.total_updates),
                      static_cast<unsigned>(lst.sparse_skips),
                      static_cast<unsigned>(lst.fedavg_rounds),
                      static_cast<unsigned>(lst.ram_bytes),
                      static_cast<unsigned>(g_store ? g_store->knowledge_graph().triple_count() : 0U),
                      static_cast<unsigned>(g_llm ? tiny_llm_zo_step_count(g_llm) : 0U),
                      static_cast<unsigned>(g_mamba_kws ? voice_mamba_ram_bytes(g_mamba_kws) : 0U));
        return std::string(buf);
    };
    whandlers.on_learning_export = []() {
        return g_learner.export_fedavg_json();
    };
    whandlers.on_learning_fedavg = [](const std::string& payload, float peer_weight) {
        return g_learner.merge_fedavg_json(payload, peer_weight);
    };
    whandlers.on_kg_query = [](const std::string& topic, const std::string& a,
                               const std::string& b, const std::string& c) {
        if (!g_store) return std::string("{}");
        hdc::VsaAnswer ans;
        if (!a.empty() && !b.empty() && !c.empty()) {
            ans = g_store->knowledge_graph().solve_analogy(a, b, c, g_store->encoder());
        } else {
            ans = g_store->knowledge_graph().multi_hop_reason(topic, 2);
        }
        std::string safe = ans.answer;
        for (char& ch : safe) {
            if (ch == '"' || ch == '\\') ch = '\'';
        }
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "{\"found\":%s,\"confidence\":%.3f,\"triples\":%u,\"answer\":\"%s\"}",
                      ans.found ? "true" : "false",
                      static_cast<double>(ans.confidence),
                      static_cast<unsigned>(g_store->knowledge_graph().triple_count()),
                      safe.c_str());
        return std::string(buf);
    };
    whandlers.on_interrupt = []() {
        trigger_barge_in_interrupt();
        return true;
    };
    whandlers.on_persona = [](const std::string& level, const std::string& voice_persona) {
        const std::string lv = webui::to_lower_copy(level);
        g_study_level = (lv == "student" || lv == "degree" || lv == "phd" || lv == "professor") ? lv : "degree";
        g_persona_prefix = format_persona_prefix(g_study_level);
        if (g_tts) {
            voice_tts_set_persona(g_tts, map_voice_persona(voice_persona));
        }
        pin_active_persona_prompt();
        return true;
    };
    webui::start(wcfg, g_store, std::move(whandlers));

    print_stats();
    print_help();

    char line_buf[640];
    while (true) {
        std::printf("ai> ");
        std::fflush(stdout);

        if (!std::fgets(line_buf, sizeof(line_buf), stdin)) {
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }
        std::string line(line_buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "help") {
            print_help();
        } else if (cmd == "add") {
            std::string id, text;
            iss >> id;
            std::getline(iss, text);
            if (!text.empty() && text.front() == ' ') text.erase(0, 1);
            if (!id.empty() && !text.empty()) {
                const bool ok = store.add_fact(id, text);
                if (ok) sync_asr_context_from_text(text);
                std::printf("%s\n", ok ? "OK" : "ERR");
            }
        } else if (cmd == "del") {
            std::string id;
            iss >> id;
            std::printf("%s\n", store.delete_fact(id) ? "DELETED" : "NOT FOUND");
        } else if (cmd == "query") {
            size_t k = 3;
            iss >> k;
            std::string q;
            std::getline(iss, q);
            if (!q.empty() && q.front() == ' ') q.erase(0, 1);
            const auto res = store.query(q, k);
            for (size_t i = 0; i < res.size(); ++i) {
                std::printf("  #%u [%s] dist=%u sim=%.3f : %s\n",
                            static_cast<unsigned>(i + 1), res[i].id.c_str(),
                            static_cast<unsigned>(res[i].hamming_distance),
                            res[i].similarity, res[i].text.c_str());
            }
        } else if (cmd == "ask") {
            std::string q;
            std::getline(iss, q);
            if (!q.empty() && q.front() == ' ') q.erase(0, 1);
            if (!q.empty()) run_rag_pipeline(q, /*speak_reply=*/g_i2s_ready, esp_timer_get_time());
        } else if (cmd == "say") {
            std::string txt;
            std::getline(iss, txt);
            if (!txt.empty() && txt.front() == ' ') txt.erase(0, 1);
            if (!txt.empty() && g_tts) {
                voice_i2s_set_mic_muted(true);
                const size_t n = voice_tts_synthesize(g_tts, txt.c_str(), tts_pcm_to_i2s, nullptr);
                voice_i2s_set_mic_muted(false);
                std::printf("Spoke %u samples (%.2f s)\n",
                            static_cast<unsigned>(n), static_cast<double>(n) / VOICE_SAMPLE_RATE_HZ);
            }
        } else if (cmd == "voice") {
            std::string mode;
            iss >> mode;
            g_voice_en = (mode == "on");
            std::printf("Live voice listening: %s\n", g_voice_en ? "ON" : "OFF");
        } else if (cmd == "wake") {
            std::string mode;
            iss >> mode;
            if (g_wake) {
                voice_wake_set_enabled(g_wake, mode == "on");
                std::printf("Offline wake-word gate: %s\n", voice_wake_is_enabled(g_wake) ? "ON" : "OFF");
            }
        } else if (cmd == "wake_enroll") {
            if (g_wake && g_i2s_ready) {
                voice_wake_start_enroll(g_wake);
                g_voice_en = true;
                std::printf("Speak your wake phrase (e.g. 'Hey Buddy') clearly now...\n");
            } else {
                std::printf("I2S mic not ready for wake-word enrollment.\n");
            }
        } else if (cmd == "pin") {
            std::string new_pin;
            iss >> new_pin;
            if (new_pin == "off" || new_pin == "none") {
                webui::set_student_pin("");
                std::printf("Student Lock PIN disabled.\n");
            } else if (webui::set_student_pin(new_pin)) {
                std::printf("Student Lock PIN updated (active).\n");
            } else {
                std::printf("Usage: pin <4-to-16-char PIN> or pin off\n");
            }
        } else if (cmd == "kg") {
            std::string topic;
            std::getline(iss, topic);
            if (!topic.empty() && topic.front() == ' ') topic.erase(0, 1);
            const auto ans = store.knowledge_graph().multi_hop_reason(topic, 2);
            std::printf("%s\n", ans.found ? ans.answer.c_str() : "No matching VSA triple chain found.");
        } else if (cmd == "analogy") {
            std::string aa, bb, cc;
            iss >> aa >> bb >> cc;
            const auto ans = store.knowledge_graph().solve_analogy(aa, bb, cc, store.encoder());
            std::printf("%s\n", ans.found ? ans.answer.c_str() : "No VSA analogy found yet.");
        } else if (cmd == "learn_stats") {
            const auto lst = g_learner.stats();
            std::printf("FQT+TinTin+ProtoNet: updates=%u sparse_skips=%u fedavg_rounds=%u ram=%u B | ZO steps=%u | KG triples=%u\n",
                        static_cast<unsigned>(lst.total_updates),
                        static_cast<unsigned>(lst.sparse_skips),
                        static_cast<unsigned>(lst.fedavg_rounds),
                        static_cast<unsigned>(lst.ram_bytes),
                        static_cast<unsigned>(g_llm ? tiny_llm_zo_step_count(g_llm) : 0U),
                        static_cast<unsigned>(store.knowledge_graph().triple_count()));
        } else if (cmd == "feedback") {
            std::string kind, agent;
            iss >> kind;
            std::getline(iss, agent);
            if (!agent.empty() && agent.front() == ' ') agent.erase(0, 1);
            hdc::Hypervector2048 hv;
            store.encoder().encode(g_followup.last_topic().empty() ? "study" : g_followup.last_topic(), hv);
            const bool pos = (kind == "good" || kind == "yes" || kind == "1");
            g_learner.observe_feedback(hv, map_agent_name_to_class(agent), pos);
            std::printf("Recorded %s feedback for %s.\n", pos ? "positive" : "negative", agent.empty() ? "Topic Mentor" : agent.c_str());
        } else if (cmd == "fedavg") {
            std::printf("%s\n", g_learner.export_fedavg_json().c_str());
        } else if (cmd == "weak") {
            std::printf("%s\n", g_weak_tracker.try_weak_topic_reply("what are my weak topics", "").c_str());
        } else if (cmd == "list") {
            for (const auto& f : store.list_facts()) {
                std::printf("  [%s] %s\n", f.id.c_str(), f.text.c_str());
            }
        } else if (cmd == "stats") {
            print_stats();
        } else if (cmd == "compact") {
            std::printf("%s\n", store.compact() ? "COMPACTED" : "ERR");
        } else if (cmd == "bench") {
            size_t n = 1000;
            iss >> n;
            run_hdc_benchmark(n);
        } else if (cmd == "duplex") {
            std::string mode;
            iss >> mode;
            g_duplex_barge_in = (mode == "on");
            std::printf("Full-duplex barge-in: %s\n", g_duplex_barge_in ? "ON" : "OFF");
        } else if (cmd == "llm_bench") {
            run_rag_pipeline("What is the ground state energy of hydrogen?", /*speak_reply=*/false, 0);
        } else if (cmd == "clear") {
            std::printf("%s\n", store.clear() ? "CLEARED" : "ERR");
        } else {
            std::printf("Unknown command '%s'. Type 'help'.\n", cmd.c_str());
        }
    }
}
