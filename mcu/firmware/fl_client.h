/* FL client for EFR32xG24 (Cortex-M33): training step, int8 quantization,
 * DP noise, and the Bonawitz SecAgg client. All memory is static so the
 * linker map gives the real RAM footprint.
 *
 * Compile-time configuration (pass with -D):
 *   HIDDEN      hidden width (model-size knob)
 *   LAST_LAYER  1 = only W2/b2 are trained; W1/b1 are frozen and live in flash
 *   QUANT_INT8  1 = int8 updates (16-bit SecAgg field), 0 = fp32 (32-bit fixed point)
 *   GROUP       SecAgg group size (1 = SecAgg off)
 */
#ifndef FL_CLIENT_H
#define FL_CLIENT_H
#include <stdint.h>

#ifndef HIDDEN
#define HIDDEN 64
#endif
#ifndef LAST_LAYER
#define LAST_LAYER 0
#endif
#ifndef QUANT_INT8
#define QUANT_INT8 1
#endif
#ifndef GROUP
#define GROUP 1
#endif

#define D_IN 561
#define N_OUT 6
#define P1 (HIDDEN * D_IN + HIDDEN)
#define P2 (N_OUT * HIDDEN + N_OUT)
#if LAST_LAYER
#define P_TRAIN P2
#else
#define P_TRAIN (P1 + P2)
#endif

#define SA_ID 2
#define SA_NONCE 12
#define SA_TAG 16
#define SA_SHARE_PT (2 * SA_ID + 64)                       /* ids + s-share + b-share */
#define SA_CT (SA_ID + SA_NONCE + SA_SHARE_PT + SA_TAG)   /* 98 B on the wire */

/* model + sample */
extern float x_buf[D_IN];
void fl_train_step(int label, float lr);         /* one SGD step on x_buf, accumulates the update */
void fl_reset_update(void);
float fl_clip_and_noise(float clip, float sigma); /* client-level DP; returns pre-clip L2 norm */
void fl_encode(float range);                      /* int8 (or fixed point) + SecAgg field encoding, in place */

/* SecAgg client (Bonawitz et al. 2017), ids are 1..GROUP */
void sa_round0(uint8_t out_pks[64]);
void sa_set_peer_keys(int peer, const uint8_t pks[64]);
void sa_round1(int me, void (*send)(int to, const uint8_t ct[SA_CT]));
void sa_store_ct(int from, const uint8_t ct[SA_CT]);
void sa_round2(int me);                           /* masks the encoded update in place */
int  sa_round3(int me, const uint8_t *survivor, void (*send)(int about, const uint8_t share[SA_ID + 32]));

/* entropy: TRNG on the board; ChaCha20 DRBG here */
void rng_bytes(uint8_t *out, uint32_t n);
#endif
