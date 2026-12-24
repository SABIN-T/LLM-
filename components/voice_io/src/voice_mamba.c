#include "voice_mamba.h"
#include "tiny_llm_simd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct VoiceMamba {
    VoiceMambaHeader hdr;
    size_t ram_bytes;

    /* Linear input projection: x_proj = in_proj * mel_in + in_bias [d_model] */
    float* in_proj;      /* [d_model * d_in] */
    float* in_bias;      /* [d_model] */

    /* Causal depthwise Conv1D: [d_model * d_conv] */
    float* conv_w;
    float* conv_b;

    /* Selective SSM parameters (MambaLite-Micro Eq. 3-4) */
    float* A_log;        /* [d_model * d_state] (negative via -exp(A_log)) */
    float* D_skip;       /* [d_model] */
    float* x_proj_B;     /* [d_state * d_model] */
    float* x_proj_C;     /* [d_state * d_model] */
    float* dt_proj_w;    /* [d_model * d_model] */
    float* dt_proj_b;    /* [d_model] */

    /* Classifier head: [n_classes * d_model] */
    float* head_w;
    float* head_b;

    /* Streaming state (O(D*N) instead of O(B*D*L*N)!) */
    float* conv_ring;    /* [d_conv * d_model] */
    float* ssm_state;    /* [d_model * d_state] */
    uint32_t conv_pos;

    /* Lifetime-aliased scratch buffers (single arena, MambaLite-Micro Sec. 2.3) */
    float* u_buf;        /* [d_model] */
    float* dt_buf;       /* [d_model] */
    float* B_buf;        /* [d_state] */
    float* C_buf;        /* [d_state] */
    float* y_buf;        /* [d_model] */
};

static inline float mamba_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return tiny_llm_fast_expf(x);
    return logf(1.0f + tiny_llm_fast_expf(x));
}

static inline float mamba_silu(float x) {
    return x / (1.0f + tiny_llm_fast_expf(-x));
}

static float* alloc_f32(size_t n, size_t* counter) {
    if (n == 0) return NULL;
    float* p = (float*)calloc(n, sizeof(float));
    if (p && counter) *counter += n * sizeof(float);
    return p;
}

static bool alloc_mamba_buffers(VoiceMamba* m) {
    const size_t DI = m->hdr.d_in;
    const size_t D  = m->hdr.d_model;
    const size_t N  = m->hdr.d_state;
    const size_t K  = m->hdr.d_conv;
    const size_t C  = m->hdr.n_classes;

    m->ram_bytes = sizeof(VoiceMamba);
    m->in_proj   = alloc_f32(D * DI, &m->ram_bytes);
    m->in_bias   = alloc_f32(D, &m->ram_bytes);
    m->conv_w    = alloc_f32(D * K, &m->ram_bytes);
    m->conv_b    = alloc_f32(D, &m->ram_bytes);
    m->A_log     = alloc_f32(D * N, &m->ram_bytes);
    m->D_skip    = alloc_f32(D, &m->ram_bytes);
    m->x_proj_B  = alloc_f32(N * D, &m->ram_bytes);
    m->x_proj_C  = alloc_f32(N * D, &m->ram_bytes);
    m->dt_proj_w = alloc_f32(D * D, &m->ram_bytes);
    m->dt_proj_b = alloc_f32(D, &m->ram_bytes);
    m->head_w    = alloc_f32(C * D, &m->ram_bytes);
    m->head_b    = alloc_f32(C, &m->ram_bytes);

    m->conv_ring = alloc_f32(K * D, &m->ram_bytes);
    m->ssm_state = alloc_f32(D * N, &m->ram_bytes);

    m->u_buf     = alloc_f32(D, &m->ram_bytes);
    m->dt_buf    = alloc_f32(D, &m->ram_bytes);
    m->B_buf     = alloc_f32(N, &m->ram_bytes);
    m->C_buf     = alloc_f32(N, &m->ram_bytes);
    m->y_buf     = alloc_f32(D, &m->ram_bytes);

    return m->in_proj && m->in_bias && m->conv_w && m->conv_b &&
           m->A_log && m->D_skip && m->x_proj_B && m->x_proj_C &&
           m->dt_proj_w && m->dt_proj_b && m->head_w && m->head_b &&
           m->conv_ring && m->ssm_state && m->u_buf && m->dt_buf &&
           m->B_buf && m->C_buf && m->y_buf;
}

void voice_mamba_destroy(VoiceMamba* m) {
    if (!m) return;
    free(m->in_proj);   free(m->in_bias);
    free(m->conv_w);    free(m->conv_b);
    free(m->A_log);     free(m->D_skip);
    free(m->x_proj_B);  free(m->x_proj_C);
    free(m->dt_proj_w); free(m->dt_proj_b);
    free(m->head_w);    free(m->head_b);
    free(m->conv_ring); free(m->ssm_state);
    free(m->u_buf);     free(m->dt_buf);
    free(m->B_buf);     free(m->C_buf);
    free(m->y_buf);
    free(m);
}

VoiceMamba* voice_mamba_create_default(void) {
    VoiceMamba* m = (VoiceMamba*)calloc(1, sizeof(VoiceMamba));
    if (!m) return NULL;
    m->hdr.magic     = VOICE_MAMBA_MAGIC;
    m->hdr.version   = VOICE_MAMBA_VERSION;
    m->hdr.d_in      = 40U;
    m->hdr.d_model   = 32U;
    m->hdr.d_state   = 8U;
    m->hdr.d_conv    = 4U;
    m->hdr.n_classes = 4U;  /* 0=silence, 1=wake, 2=question, 3=stop */

    if (!alloc_mamba_buffers(m)) {
        voice_mamba_destroy(m);
        return NULL;
    }

    /* Stable HiPPO-like diagonal initialization for A_log and small deterministic weights */
    uint32_t rng = 0x25090548U;
    const size_t D = m->hdr.d_model;
    const size_t N = m->hdr.d_state;
    const size_t DI = m->hdr.d_in;
    const size_t K = m->hdr.d_conv;
    const size_t C = m->hdr.n_classes;

    for (size_t i = 0; i < D * DI; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        m->in_proj[i] = ((float)(rng & 0xFFFFU) / 32768.0f - 1.0f) * 0.08f;
    }
    for (size_t d = 0; d < D; ++d) {
        m->conv_w[d * K + (K - 1)] = 1.0f;
        m->D_skip[d] = 1.0f;
        m->dt_proj_b[d] = -2.0f;
        for (size_t n = 0; n < N; ++n) {
            m->A_log[d * N + n] = logf((float)(n + 1U));
        }
    }
    for (size_t i = 0; i < C * D; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        m->head_w[i] = ((float)(rng & 0xFFFFU) / 32768.0f - 1.0f) * 0.05f;
    }
    voice_mamba_reset(m);
    return m;
}

bool voice_mamba_load(VoiceMamba** out_m, const char* file_path) {
    if (!out_m || !file_path) return false;
    *out_m = NULL;
    FILE* fp = fopen(file_path, "rb");
    if (!fp) return false;

    VoiceMamba* m = (VoiceMamba*)calloc(1, sizeof(VoiceMamba));
    if (!m) { fclose(fp); return false; }

    if (fread(&m->hdr, 1, sizeof(VoiceMambaHeader), fp) != sizeof(VoiceMambaHeader) ||
        m->hdr.magic != VOICE_MAMBA_MAGIC || m->hdr.version != VOICE_MAMBA_VERSION ||
        m->hdr.d_in == 0 || m->hdr.d_model == 0 || m->hdr.d_state == 0 ||
        m->hdr.d_conv == 0 || m->hdr.n_classes == 0 || m->hdr.n_classes > VOICE_MAMBA_MAX_CLS) {
        fclose(fp);
        voice_mamba_destroy(m);
        return false;
    }

    if (!alloc_mamba_buffers(m)) {
        fclose(fp);
        voice_mamba_destroy(m);
        return false;
    }

    const size_t DI = m->hdr.d_in;
    const size_t D  = m->hdr.d_model;
    const size_t N  = m->hdr.d_state;
    const size_t K  = m->hdr.d_conv;
    const size_t C  = m->hdr.n_classes;

    bool ok =
        fread(m->in_proj,   sizeof(float), D * DI, fp) == D * DI &&
        fread(m->in_bias,   sizeof(float), D,      fp) == D &&
        fread(m->conv_w,    sizeof(float), D * K,  fp) == D * K &&
        fread(m->conv_b,    sizeof(float), D,      fp) == D &&
        fread(m->A_log,     sizeof(float), D * N,  fp) == D * N &&
        fread(m->D_skip,    sizeof(float), D,      fp) == D &&
        fread(m->x_proj_B,  sizeof(float), N * D,  fp) == N * D &&
        fread(m->x_proj_C,  sizeof(float), N * D,  fp) == N * D &&
        fread(m->dt_proj_w, sizeof(float), D * D,  fp) == D * D &&
        fread(m->dt_proj_b, sizeof(float), D,      fp) == D &&
        fread(m->head_w,    sizeof(float), C * D,  fp) == C * D &&
        fread(m->head_b,    sizeof(float), C,      fp) == C;
    fclose(fp);

    if (!ok) {
        voice_mamba_destroy(m);
        return false;
    }
    voice_mamba_reset(m);
    *out_m = m;
    return true;
}

void voice_mamba_reset(VoiceMamba* m) {
    if (!m) return;
    memset(m->conv_ring, 0, (size_t)m->hdr.d_conv * m->hdr.d_model * sizeof(float));
    memset(m->ssm_state, 0, (size_t)m->hdr.d_model * m->hdr.d_state * sizeof(float));
    m->conv_pos = 0U;
}

int32_t voice_mamba_step(VoiceMamba* m, const float* mel_in, float* out_logits) {
    if (!m || !mel_in) return -1;

    const size_t DI = m->hdr.d_in;
    const size_t D  = m->hdr.d_model;
    const size_t N  = m->hdr.d_state;
    const size_t K  = m->hdr.d_conv;
    const size_t C  = m->hdr.n_classes;

    /* 1. Input projection -> conv_ring slot */
    const uint32_t slot = m->conv_pos;
    float* ring_row = m->conv_ring + (size_t)slot * D;
    for (size_t d = 0; d < D; ++d) {
        const float* wp = m->in_proj + d * DI;
        float acc = m->in_bias[d];
        for (size_t i = 0; i < DI; ++i) acc += wp[i] * mel_in[i];
        ring_row[d] = acc;
    }

    /* 2. Causal depthwise Conv1D + SiLU */
    for (size_t d = 0; d < D; ++d) {
        const float* cw = m->conv_w + d * K;
        float acc = m->conv_b[d];
        for (size_t k = 0; k < K; ++k) {
            const size_t lag  = (K - 1U) - k;
            const size_t ridx = (slot + K - lag) % K;
            acc += m->conv_ring[ridx * D + d] * cw[k];
        }
        m->u_buf[d] = mamba_silu(acc);
    }
    m->conv_pos = (slot + 1U) % (uint32_t)K;

    /* 3. Selective parameters B, C, dt from u_buf */
    for (size_t n = 0; n < N; ++n) {
        const float* wb = m->x_proj_B + n * D;
        const float* wc = m->x_proj_C + n * D;
        float sb = 0.0f, sc = 0.0f;
        for (size_t d = 0; d < D; ++d) {
            sb += wb[d] * m->u_buf[d];
            sc += wc[d] * m->u_buf[d];
        }
        m->B_buf[n] = sb;
        m->C_buf[n] = sc;
    }
    for (size_t d = 0; d < D; ++d) {
        const float* wd = m->dt_proj_w + d * D;
        float s = m->dt_proj_b[d];
        for (size_t j = 0; j < D; ++j) s += wd[j] * m->u_buf[j];
        m->dt_buf[d] = mamba_softplus(s);
    }

    /* 4. Fused on-the-fly Selective SSM recurrence (MambaLite-Micro Eq. 3-4):
     *    h[d,n] = exp(dt[d] * (-exp(A_log[d,n]))) * h[d,n] + dt[d] * B[n] * u[d]
     *    y[d]   = sum_n(h[d,n] * C[n]) + D_skip[d] * u[d]
     */
    for (size_t d = 0; d < D; ++d) {
        const float u  = m->u_buf[d];
        const float dt = m->dt_buf[d];
        float* h_row   = m->ssm_state + d * N;
        const float* a_row = m->A_log + d * N;
        float y = m->D_skip[d] * u;
        for (size_t n = 0; n < N; ++n) {
            const float A = -tiny_llm_fast_expf(a_row[n]);
            const float A_bar = tiny_llm_fast_expf(dt * A);
            const float h_new = A_bar * h_row[n] + (dt * m->B_buf[n] * u);
            h_row[n] = h_new;
            y += h_new * m->C_buf[n];
        }
        m->y_buf[d] = y;
    }

    /* 5. Classifier head */
    int32_t best_cls = 0;
    float best_val = -1e30f;
    for (size_t c = 0; c < C; ++c) {
        const float* hw = m->head_w + c * D;
        float v = m->head_b[c];
        for (size_t d = 0; d < D; ++d) v += hw[d] * m->y_buf[d];
        if (out_logits) out_logits[c] = v;
        if (v > best_val) {
            best_val = v;
            best_cls = (int32_t)c;
        }
    }
    return best_cls;
}

size_t voice_mamba_num_classes(const VoiceMamba* m) {
    return m ? m->hdr.n_classes : 0U;
}

size_t voice_mamba_ram_bytes(const VoiceMamba* m) {
    return m ? m->ram_bytes : 0U;
}
