#include "shamir.h"

#include "fl_client.h"

/* GF(2^8) with the AES polynomial 0x11B, generator 3 (tables built once, kept in RAM: 768 B) */
static uint8_t gf_exp[512], gf_log[256];
static int gf_ready = 0;

static void gf_init(void) {
    uint8_t x = 1;
    for (int i = 0; i < 255; i++) {
        gf_exp[i] = x;
        gf_log[x] = (uint8_t)i;
        uint8_t x2 = (uint8_t)(x << 1) ^ ((x & 0x80) ? 0x1B : 0);
        x = x2 ^ x;
    }
    for (int i = 255; i < 512; i++) gf_exp[i] = gf_exp[i - 255];
    gf_ready = 1;
}

static inline uint8_t gf_mul(uint8_t a, uint8_t b) {
    if (!a || !b) return 0;
    return gf_exp[gf_log[a] + gf_log[b]];
}

void shamir_split(const uint8_t secret[32], int n, int t, uint8_t out[][32]) {
    if (!gf_ready) gf_init();
    uint8_t coeff[32]; /* one coefficient row at a time, re-drawn per degree */
    for (int x = 1; x <= n; x++)
        for (int b = 0; b < 32; b++) out[x - 1][b] = secret[b];
    for (int d = 1; d < t; d++) {
        rng_bytes(coeff, 32);
        for (int x = 1; x <= n; x++) {
            uint8_t xp = 1;
            for (int e = 0; e < d; e++) xp = gf_mul(xp, (uint8_t)x);
            for (int b = 0; b < 32; b++) out[x - 1][b] ^= gf_mul(coeff[b], xp);
        }
    }
}
