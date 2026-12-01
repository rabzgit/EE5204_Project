"""Byte-wise Shamir secret sharing over GF(2^8) (AES polynomial 0x11B).

Byte-wise sharing keeps shares the same size as the secret (32 B for a key),
which is what a microcontroller implementation would do. Share x-coordinates
are client ids 1..n (n <= 255).
"""
from __future__ import annotations

import os

import numpy as np

_EXP = np.zeros(512, np.int64)
_LOG = np.zeros(256, np.int64)
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    # multiply by generator 3: x*2 ^ x, reduced mod 0x11B
    _x2 = _x << 1
    if _x2 & 0x100:
        _x2 ^= 0x11B
    _x = _x2 ^ _x
_EXP[255:510] = _EXP[:255]


def _mul(a, b):
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    r = _EXP[(_LOG[a] + _LOG[b]) % 255]
    return np.where((a == 0) | (b == 0), 0, r)


def _inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError
    return int(_EXP[(255 - _LOG[a]) % 255])


def split(secret: bytes, n: int, t: int) -> dict[int, bytes]:
    """Split into n shares; any t reconstruct, t-1 reveal nothing."""
    assert 1 <= t <= n <= 255
    s = np.frombuffer(secret, np.uint8).astype(np.int64)
    coeffs = [np.frombuffer(os.urandom(len(secret)), np.uint8).astype(np.int64) for _ in range(t - 1)]
    out = {}
    for x in range(1, n + 1):
        y = s.copy()
        xp = 1
        for c in coeffs:
            xp = int(_mul(xp, x))
            y ^= _mul(c, xp)
        out[x] = y.astype(np.uint8).tobytes()
    return out


def combine(shares: dict[int, bytes]) -> bytes:
    xs = list(shares)
    acc = np.zeros(len(next(iter(shares.values()))), np.int64)
    for i in xs:
        num, den = 1, 1
        for j in xs:
            if j != i:
                num = int(_mul(num, j))
                den = int(_mul(den, j ^ i))
        li = int(_mul(num, _inv(den)))
        acc ^= _mul(np.frombuffer(shares[i], np.uint8).astype(np.int64), li)
    return acc.astype(np.uint8).tobytes()
