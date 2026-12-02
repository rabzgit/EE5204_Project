/* Entry points for the emulator (mcu/emulate.py). Each runs one unit of work so
 * instructions/cycles per operation can be counted. They reuse the client's own
 * buffers, so they add almost nothing to the RAM footprint. */
#include <string.h>

#include "fl_client.h"
#include "monocypher/monocypher.h"
#include "shamir.h"

uint8_t k32[32] = {9}, k32b[32] = {7}, o32[32]; /* global: read back by tests */
uint8_t blk[256];

#if GROUP > 1
static void nosend(int to, const uint8_t *m) { (void)to; (void)m; }
#endif

void bench_nop(void) {}
void bench_x25519_pub(void) { crypto_x25519_public_key(o32, k32); }
void bench_x25519_dh(void) { crypto_x25519(o32, k32, k32b); }
void bench_kdf(void) { uint8_t m[36] = {0}; crypto_blake2b(o32, 32, m, 36); }
void bench_aead_enc(void) {
    crypto_aead_ctx c;
    crypto_aead_init_ietf(&c, k32, blk);
    crypto_aead_write(&c, blk + 16, blk + 100, 0, 0, blk + 120, 68);
}
void bench_aead_roundtrip(void) {
    uint8_t ct[68], mac[16];
    crypto_aead_ctx c;
    crypto_aead_init_ietf(&c, k32, blk);
    crypto_aead_write(&c, ct, mac, 0, 0, blk + 120, 68);
    crypto_aead_init_ietf(&c, k32, blk);
    crypto_aead_read(&c, blk + 16, mac, 0, 0, ct, 68);
}
void bench_prg(int nblocks) { /* nblocks x 64 B of ChaCha20 keystream */
    static const uint8_t nonce[12] = {0};
    uint32_t ctr = 0;
    for (int i = 0; i < nblocks; i++) ctr = crypto_chacha20_ietf(blk, 0, 64, k32, nonce, ctr);
}
uint8_t bench_shares[16][32]; /* global so tests can read the shares back */
void bench_shamir(int n) { /* split one 32 B secret, threshold n/2+1 */
    shamir_split(k32, n, n / 2 + 1, bench_shares);
}
void bench_train_step(int label) { fl_train_step(label, 0.05f); }
void bench_dp(void) { fl_clip_and_noise(0.5f, 0.1f); }
void bench_encode(void) { fl_encode(0.01f); }
#if GROUP > 1
void bench_sa_round0(void) { sa_round0(blk); }
void bench_sa_round1(int me) {
    for (int v = 1; v <= GROUP; v++) sa_set_peer_keys(v, blk); /* any 64 B; cost is key-independent */
    sa_round1(me, nosend);
}
void bench_sa_round2(int me) { sa_round2(me); }
#endif

typedef void (*fn)(void);
__attribute__((used, section(".bench"))) const fn bench_table[] = {
    (fn)bench_nop, (fn)bench_x25519_pub, (fn)bench_x25519_dh, (fn)bench_kdf, (fn)bench_aead_enc,
    (fn)bench_aead_roundtrip, (fn)bench_prg, (fn)bench_shamir, (fn)bench_train_step, (fn)bench_dp,
    (fn)bench_encode,
#if GROUP > 1
    (fn)bench_sa_round0, (fn)bench_sa_round1, (fn)bench_sa_round2, (fn)sa_round3, (fn)sa_store_ct,
#endif
};
