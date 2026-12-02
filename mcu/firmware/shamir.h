#ifndef SHAMIR_H
#define SHAMIR_H
#include <stdint.h>
/* Byte-wise Shamir over GF(2^8), same field/encoding as fedpriv/shamir.py.
 * Share for client x (1..n) is written to out[x-1]. */
void shamir_split(const uint8_t secret[32], int n, int t, uint8_t out[][32]);
#endif
