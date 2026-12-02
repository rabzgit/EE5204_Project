#include "fl_client.h"

#include <math.h>
#include <string.h>

#include "monocypher/monocypher.h"
#include "shamir.h"

/* ------------------------------------------------------------------ model */
#if LAST_LAYER
/* Frozen feature extractor: written once at deployment, read-only -> flash.
 * Defined in weights.c (separate translation unit) so the compiler cannot
 * constant-fold the forward pass. */
extern const float W1[HIDDEN * D_IN];
extern const float b1[HIDDEN];
#else
float W1[HIDDEN * D_IN];
float b1[HIDDEN];
#endif
float W2[N_OUT * HIDDEN];
float b2[N_OUT];

float x_buf[D_IN];
static float z1[HIDDEN], hid[HIDDEN], prob[N_OUT];
#if !LAST_LAYER
static float dz1[HIDDEN];
#endif

/* The update lives in one buffer that is re-used in place:
 * float delta -> int8 / int16 / fixed point -> masked SecAgg vector. */
typedef union {
    float f[P_TRAIN];
    uint32_t u32[P_TRAIN];
    uint16_t u16[P_TRAIN];
    int8_t i8[P_TRAIN];
} update_t;
update_t upd;

void fl_reset_update(void) { memset(&upd, 0, sizeof upd); }

void fl_train_step(int label, float lr) {
    /* forward */
    for (int j = 0; j < HIDDEN; j++) {
        const float *w = &W1[j * D_IN];
        float s = b1[j];
        for (int i = 0; i < D_IN; i++) s += w[i] * x_buf[i];
        z1[j] = s;
        hid[j] = s > 0.f ? s : 0.f;
    }
    float mx = -1e30f;
    for (int c = 0; c < N_OUT; c++) {
        const float *w = &W2[c * HIDDEN];
        float s = b2[c];
        for (int j = 0; j < HIDDEN; j++) s += w[j] * hid[j];
        prob[c] = s;
        if (s > mx) mx = s;
    }
    float tot = 0.f;
    for (int c = 0; c < N_OUT; c++) { prob[c] = expf(prob[c] - mx); tot += prob[c]; }
    for (int c = 0; c < N_OUT; c++) prob[c] /= tot;
    prob[label] -= 1.f; /* prob now holds dL/dz2 */

#if !LAST_LAYER
    for (int j = 0; j < HIDDEN; j++) { /* uses W2 before it is updated */
        float s = 0.f;
        if (z1[j] > 0.f)
            for (int c = 0; c < N_OUT; c++) s += prob[c] * W2[c * HIDDEN + j];
        dz1[j] = s;
    }
#endif
    /* SGD on the local copy + accumulate the update (layout: [W1 b1] W2 b2) */
    float *d = upd.f;
#if !LAST_LAYER
    for (int j = 0; j < HIDDEN; j++) {
        float g = lr * dz1[j];
        if (g != 0.f) {
            float *w = &W1[j * D_IN];
            float *dd = &d[j * D_IN];
            for (int i = 0; i < D_IN; i++) { float s = g * x_buf[i]; w[i] -= s; dd[i] -= s; }
        }
    }
    for (int j = 0; j < HIDDEN; j++) { float s = lr * dz1[j]; b1[j] -= s; d[HIDDEN * D_IN + j] -= s; }
    d += P1;
#endif
    for (int c = 0; c < N_OUT; c++) {
        float g = lr * prob[c];
        for (int j = 0; j < HIDDEN; j++) { float s = g * hid[j]; W2[c * HIDDEN + j] -= s; d[c * HIDDEN + j] -= s; }
    }
    for (int c = 0; c < N_OUT; c++) { float s = lr * prob[c]; b2[c] -= s; d[N_OUT * HIDDEN + c] -= s; }
}

/* ------------------------------------------------------------------ entropy
 * On the board: Secure Engine TRNG. Here: ChaCha20 DRBG (also a sound choice
 * for DP noise, which must come from a cryptographic RNG). */
static uint8_t drbg_key[32] = {1};
static uint64_t drbg_ctr = 0;
void rng_bytes(uint8_t *out, uint32_t n) {
    static const uint8_t nonce[12] = {0};
    drbg_ctr = crypto_chacha20_ietf(out, 0, n, drbg_key, nonce, (uint32_t)drbg_ctr);
}

/* ------------------------------------------------------------------ DP */
float fl_clip_and_noise(float clip, float sigma) {
    float n2 = 0.f;
    for (int i = 0; i < P_TRAIN; i++) n2 += upd.f[i] * upd.f[i];
    float norm = sqrtf(n2);
    float scale = norm > clip ? clip / norm : 1.f;
    float sd = sigma * clip;
    uint32_t r[16]; /* 64 B of DRBG output -> 8 Box-Muller pairs */
    int k = 16;
    for (int i = 0; i < P_TRAIN; i += 2) {
        if (k >= 16) { rng_bytes((uint8_t *)r, sizeof r); k = 0; }
        float u1 = ((r[k++] >> 8) + 1) * (1.0f / 16777217.0f);
        float u2 = (r[k++] >> 8) * (1.0f / 16777216.0f);
        float rad = sd * sqrtf(-2.f * logf(u1));
        float th = 6.2831853f * u2;
        upd.f[i] = upd.f[i] * scale + rad * cosf(th);
        if (i + 1 < P_TRAIN) upd.f[i + 1] = upd.f[i + 1] * scale + rad * sinf(th);
    }
    return norm;
}

/* ------------------------------------------------------------------ encoding (in place, forward order is safe) */
void fl_encode(float range) {
#if QUANT_INT8
    float s = 127.f / range;
    for (int i = 0; i < P_TRAIN; i++) {
        float v = upd.f[i] * s;
        v = v > 127.f ? 127.f : (v < -127.f ? -127.f : v);
        int q = (int)lrintf(v);
#if GROUP > 1
        upd.u16[i] = (uint16_t)(int16_t)q; /* 16-bit SecAgg field */
#else
        upd.i8[i] = (int8_t)q;             /* sent as is */
#endif
    }
#else
    (void)range;
    for (int i = 0; i < P_TRAIN; i++) upd.u32[i] = (uint32_t)(int32_t)lrintf(upd.f[i] * 65536.f);
#endif
}

/* ------------------------------------------------------------------ SecAgg client */
#if GROUP > 1
static uint8_t c_sk[32], s_sk[32], b_seed[32];
static uint8_t peer_pk[GROUP][64];          /* c_pk || s_pk of every client */
static uint8_t inbox[GROUP][SA_CT];         /* encrypted shares received in round 1 */
#define SA_T (GROUP / 2 + 1)

static void kdf(uint8_t out[32], const uint8_t shared[32], const char *label) {
    uint8_t m[36];
    memcpy(m, shared, 32);
    memcpy(m + 32, label, 4);
    crypto_blake2b(out, 32, m, 4 + 32);
}

void sa_round0(uint8_t out_pks[64]) {
    rng_bytes(c_sk, 32);
    rng_bytes(s_sk, 32);
    crypto_x25519_public_key(out_pks, c_sk);
    crypto_x25519_public_key(out_pks + 32, s_sk);
}

void sa_set_peer_keys(int peer, const uint8_t pks[64]) { memcpy(peer_pk[peer - 1], pks, 64); }

void sa_round1(int me, void (*send)(int, const uint8_t *)) {
    static uint8_t sh_s[GROUP][32], sh_b[GROUP][32];
    rng_bytes(b_seed, 32);
    shamir_split(s_sk, GROUP, SA_T, sh_s);
    shamir_split(b_seed, GROUP, SA_T, sh_b);
    uint8_t shared[32], key[32], pt[SA_SHARE_PT], msg[SA_CT];
    for (int v = 1; v <= GROUP; v++) {
        if (v == me) { memcpy(inbox[me - 1], sh_s[v - 1], 32); memcpy(inbox[me - 1] + 32, sh_b[v - 1], 32); continue; }
        crypto_x25519(shared, c_sk, peer_pk[v - 1]);
        kdf(key, shared, "enc\0");
        pt[0] = me >> 8; pt[1] = me; pt[2] = v >> 8; pt[3] = v;
        memcpy(pt + 4, sh_s[v - 1], 32);
        memcpy(pt + 36, sh_b[v - 1], 32);
        msg[0] = me >> 8; msg[1] = me;
        rng_bytes(msg + SA_ID, SA_NONCE);
        crypto_aead_ctx ctx;
        crypto_aead_init_ietf(&ctx, key, msg + SA_ID);
        crypto_aead_write(&ctx, msg + SA_ID + SA_NONCE, msg + SA_ID + SA_NONCE + SA_SHARE_PT, 0, 0, pt, SA_SHARE_PT);
        send(v, msg);
    }
    crypto_wipe(sh_s, sizeof sh_s);
    crypto_wipe(sh_b, sizeof sh_b);
}

void sa_store_ct(int from, const uint8_t ct[SA_CT]) { memcpy(inbox[from - 1], ct, SA_CT); }

/* add (sign=+1) or subtract (sign=-1) PRG(seed) to the encoded update, streamed 64 B at a time */
static void mask_with(const uint8_t seed[32], int sign) {
    static const uint8_t nonce[12] = {0};
    uint32_t buf[16];
    uint32_t ctr = 0;
#if QUANT_INT8
    const int per = 32; /* uint16 elements per 64 B block */
    for (int i = 0; i < P_TRAIN; i += per) {
        ctr = crypto_chacha20_ietf((uint8_t *)buf, 0, 64, seed, nonce, ctr);
        const uint16_t *m = (const uint16_t *)buf;
        int n = P_TRAIN - i < per ? P_TRAIN - i : per;
        if (sign > 0) for (int j = 0; j < n; j++) upd.u16[i + j] += m[j];
        else          for (int j = 0; j < n; j++) upd.u16[i + j] -= m[j];
    }
#else
    const int per = 16;
    for (int i = 0; i < P_TRAIN; i += per) {
        ctr = crypto_chacha20_ietf((uint8_t *)buf, 0, 64, seed, nonce, ctr);
        int n = P_TRAIN - i < per ? P_TRAIN - i : per;
        if (sign > 0) for (int j = 0; j < n; j++) upd.u32[i + j] += buf[j];
        else          for (int j = 0; j < n; j++) upd.u32[i + j] -= buf[j];
    }
#endif
}

void sa_round2(int me) {
    uint8_t shared[32], seed[32];
    mask_with(b_seed, +1);
    for (int v = 1; v <= GROUP; v++) {
        if (v == me) continue;
        crypto_x25519(shared, s_sk, peer_pk[v - 1] + 32);
        kdf(seed, shared, "mask");
        mask_with(seed, v > me ? +1 : -1);
    }
}

int sa_round3(int me, const uint8_t *survivor, void (*send)(int, const uint8_t *)) {
    uint8_t shared[32], key[32], pt[SA_SHARE_PT], out[SA_ID + 32];
    for (int v = 1; v <= GROUP; v++) {
        const uint8_t *s_share, *b_share;
        if (v == me) {
            s_share = inbox[me - 1]; b_share = inbox[me - 1] + 32;
        } else {
            crypto_x25519(shared, c_sk, peer_pk[v - 1]);
            kdf(key, shared, "enc\0");
            const uint8_t *ct = inbox[v - 1];
            crypto_aead_ctx ctx;
            crypto_aead_init_ietf(&ctx, key, ct + SA_ID);
            if (crypto_aead_read(&ctx, pt, ct + SA_ID + SA_NONCE + SA_SHARE_PT, 0, 0, ct + SA_ID + SA_NONCE, SA_SHARE_PT))
                return -1;
            s_share = pt + 4; b_share = pt + 36;
        }
        out[0] = v >> 8; out[1] = v;
        memcpy(out + 2, survivor[v - 1] ? b_share : s_share, 32);
        send(v, out);
    }
    return 0;
}
#endif
