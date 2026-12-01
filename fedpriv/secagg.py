"""Secure aggregation, following Bonawitz et al. (CCS 2017, eprint 2017/281), semi-honest variant.

Rounds (per group of n clients):
  0 AdvertiseKeys : each client sends two X25519 public keys (c_pk, s_pk).
  1 ShareKeys     : each client Shamir-shares s_sk and a self-mask seed b_u,
                    encrypts share pairs to every peer with AES-GCM (key from c-key DH).
  2 MaskedInput   : y_u = x_u + PRG(b_u) + sum_{v>u} PRG(s_uv) - sum_{v<u} PRG(s_uv)  (mod 2^bits)
  3 Unmasking     : survivors reveal b-shares of survivors and s_sk-shares of dropped clients.
Server reconstructs and outputs sum_{u in survivors} x_u.

Simplifications vs. the paper (stated, not hidden): no signatures/PKI (the
active-adversary variant), no round-4 consistency check, server is honest-but-curious.

Everything a client does is counted (bytes up/down, X25519 ops, AES blocks,
GCM ops, Shamir splits) so the same numbers can be turned into MCU cost once
per-op cycle/energy figures are measured on the EFR32xG24.
"""
from __future__ import annotations

import os
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from . import shamir

PK = 32       # X25519 public key bytes
SEED = 32     # PRG seed / key bytes
ID = 2        # client id bytes on the wire
NONCE, TAG = 12, 16


@dataclass
class ClientCost:
    bytes_up: int = 0
    bytes_down: int = 0
    ops: Counter = field(default_factory=Counter)
    seconds: float = 0.0  # PC wall time for this client's crypto


def _kdf(shared: bytes, info: bytes) -> bytes:
    return HKDF(SHA256(), 32, None, info).derive(shared)


def _prg(seed: bytes, m: int, bits: int, cost: ClientCost | None) -> np.ndarray:
    nbytes = m * bits // 8
    enc = Cipher(algorithms.AES(seed), modes.CTR(b"\x00" * 16)).encryptor()
    stream = enc.update(b"\x00" * nbytes)
    if cost is not None:
        cost.ops["aes_ctr_blocks"] += -(-nbytes // 16)
    dt = np.uint16 if bits == 16 else np.uint32
    return np.frombuffer(stream, dt).astype(np.uint64)


def run(inputs: list[np.ndarray], bits: int, threshold: int | None = None,
        dropouts: set[int] = frozenset()) -> tuple[np.ndarray, list[ClientCost], dict]:
    """inputs: list of n flat uint64 arrays already encoded mod 2^bits.

    dropouts: 0-based indices of clients that vanish after ShareKeys (round 1).
    Returns (sum mod 2^bits over survivors, per-client costs, info).
    """
    assert bits in (16, 32)
    n = len(inputs)
    m = inputs[0].size
    mod = np.uint64(1 << bits)
    t = threshold or (n // 2 + 1)
    ids = list(range(1, n + 1))
    costs = [ClientCost() for _ in ids]
    survivors = [u for u in ids if (u - 1) not in dropouts]
    if len(survivors) < t:
        raise RuntimeError(f"only {len(survivors)} survivors < threshold {t}")

    # ---- Round 0: AdvertiseKeys
    c_sk, s_sk, c_pk, s_pk = {}, {}, {}, {}
    for u in ids:
        t0 = time.perf_counter()
        c_sk[u], s_sk[u] = X25519PrivateKey.generate(), X25519PrivateKey.generate()
        c_pk[u], s_pk[u] = c_sk[u].public_key(), s_sk[u].public_key()
        costs[u - 1].ops["x25519_keygen"] += 2
        costs[u - 1].seconds += time.perf_counter() - t0
        costs[u - 1].bytes_up += 2 * PK
    for u in ids:  # server broadcasts everyone's keys
        costs[u - 1].bytes_down += n * (ID + 2 * PK)

    # ---- Round 1: ShareKeys
    b_seed, inbox = {}, {u: {} for u in ids}  # inbox[v][u] = ciphertext from u to v
    for u in ids:
        cu = costs[u - 1]
        t0 = time.perf_counter()
        b_seed[u] = os.urandom(SEED)
        s_raw = s_sk[u].private_bytes_raw()
        sh_s, sh_b = shamir.split(s_raw, n, t), shamir.split(b_seed[u], n, t)
        cu.ops["shamir_split_32B"] += 2
        for v in ids:
            if v == u:
                continue
            k = _kdf(c_sk[u].exchange(c_pk[v]), b"enc")
            cu.ops["x25519_dh"] += 1
            nonce = os.urandom(NONCE)
            pt = u.to_bytes(ID, "big") + v.to_bytes(ID, "big") + sh_s[v] + sh_b[v]
            inbox[v][u] = (nonce, AESGCM(k).encrypt(nonce, pt, None))
            cu.ops["aes_gcm_enc"] += 1
            cu.bytes_up += ID + NONCE + len(pt) + TAG
        # keep own shares locally (no transmission)
        inbox[u][u] = (None, (sh_s[u], sh_b[u]))
        cu.seconds += time.perf_counter() - t0
    for v in ids:
        costs[v - 1].bytes_down += (n - 1) * (ID + NONCE + 2 * ID + 2 * SEED + TAG)

    # ---- Round 2: MaskedInputCollection (dropped clients never send)
    masked = {}
    for u in survivors:
        cu = costs[u - 1]
        t0 = time.perf_counter()
        y = (inputs[u - 1].astype(np.uint64) + _prg(b_seed[u], m, bits, cu)) % mod
        for v in ids:
            if v == u:
                continue
            seed = _kdf(s_sk[u].exchange(s_pk[v]), b"mask")
            cu.ops["x25519_dh"] += 1
            p = _prg(seed, m, bits, cu)
            y = (y + p) % mod if v > u else (y + mod - p) % mod
        masked[u] = y
        cu.seconds += time.perf_counter() - t0
        cu.bytes_up += m * bits // 8

    # ---- Round 3: Unmasking
    dropped = [u for u in ids if u not in survivors]
    s_shares = {v: {} for v in dropped}
    b_shares = {v: {} for v in survivors}
    for u in survivors:
        cu = costs[u - 1]
        cu.bytes_down += len(survivors) * ID  # survivor list
        t0 = time.perf_counter()
        for v in ids:
            if v == u:
                sh_s, sh_b = inbox[u][u][1]
            else:
                nonce, ct = inbox[u][v]
                k = _kdf(c_sk[u].exchange(c_pk[v]), b"enc")
                cu.ops["x25519_dh"] += 1
                pt = AESGCM(k).decrypt(nonce, ct, None)
                cu.ops["aes_gcm_dec"] += 1
                sh_s, sh_b = pt[2 * ID:2 * ID + SEED], pt[2 * ID + SEED:]
            if v in survivors:
                b_shares[v][u] = sh_b
            else:
                s_shares[v][u] = sh_s
            cu.bytes_up += ID + SEED
        cu.seconds += time.perf_counter() - t0

    # ---- Server: reconstruct and unmask
    t0 = time.perf_counter()
    total = np.zeros(m, np.uint64)
    for u in survivors:
        total = (total + masked[u]) % mod
    for u in survivors:
        b = shamir.combine(dict(list(b_shares[u].items())[:t]))
        total = (total + mod - _prg(b, m, bits, None)) % mod
    for v in dropped:
        sk_v = X25519PrivateKey.from_private_bytes(shamir.combine(dict(list(s_shares[v].items())[:t])))
        for u in survivors:
            p = _prg(_kdf(sk_v.exchange(s_pk[u]), b"mask"), m, bits, None)
            # survivor u added +p if v>u, -p if v<u; undo it
            total = (total + mod - p) % mod if v > u else (total + p) % mod
    info = {"server_seconds": time.perf_counter() - t0, "threshold": t,
            "survivors": len(survivors), "n": n}
    return total, costs, info


# ---- encoding helpers
def encode_int(x: np.ndarray, bits: int) -> np.ndarray:
    return (x.astype(np.int64) % (1 << bits)).astype(np.uint64)


def decode_int(x: np.ndarray, bits: int) -> np.ndarray:
    v = x.astype(np.int64)
    return np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)


def encode_fixed(x: np.ndarray, frac_bits: int = 16, bits: int = 32) -> np.ndarray:
    return encode_int(np.round(x.astype(np.float64) * (1 << frac_bits)).astype(np.int64), bits)


def decode_fixed(x: np.ndarray, frac_bits: int = 16, bits: int = 32) -> np.ndarray:
    return (decode_int(x, bits) / (1 << frac_bits)).astype(np.float32)
