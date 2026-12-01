"""Secure aggregation, following Bonawitz et al. (CCS 2017, eprint 2017/281), semi-honest variant.

Rounds (per group of n clients):
  0 AdvertiseKeys : each client sends two X25519 public keys (c_pk, s_pk).
  1 ShareKeys     : each client Shamir-shares s_sk and a self-mask seed b_u and
                    encrypts each peer's share pair with ChaCha20-Poly1305 (key from c-key DH).
  2 MaskedInput   : y_u = x_u + PRG(b_u) + sum_{v>u} PRG(s_uv) - sum_{v<u} PRG(s_uv)  (mod 2^bits)
  3 Unmasking     : survivors reveal b-shares of survivors and s_sk-shares of dropped clients.
The server reconstructs and outputs sum_{u in survivors} x_u.

Cipher suite = exactly what the C client in mcu/firmware uses (Monocypher):
  X25519 | KDF = BLAKE2b-256(shared || label) | PRG = ChaCha20 (IETF, zero nonce)
  | AEAD = ChaCha20-Poly1305 (IETF, 12-byte nonce).
So op counts here map 1:1 to the per-op cycle counts measured in emulation.

Simplifications vs. the paper (stated, not hidden): no signatures/PKI and no
round-4 consistency check (those are for the active-adversary variant). The
c-key DH is recomputed in round 3 instead of cached (saves (n-1)*32 B of client RAM).
"""
from __future__ import annotations

import hashlib
import os
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

from . import shamir

PK = 32       # X25519 public key bytes
SEED = 32     # PRG seed / key bytes
ID = 2        # client id bytes on the wire
NONCE, TAG = 12, 16
SHARE_PT = 2 * ID + 2 * SEED   # plaintext of one encrypted share pair


@dataclass
class ClientCost:
    bytes_up: int = 0
    bytes_down: int = 0
    ops: Counter = field(default_factory=Counter)
    seconds: float = 0.0  # PC wall time for this client's crypto


def kdf(shared: bytes, label: bytes) -> bytes:
    return hashlib.blake2b(shared + label, digest_size=32).digest()


def prg(seed: bytes, m: int, bits: int, cost: ClientCost | None = None) -> np.ndarray:
    nbytes = m * bits // 8
    enc = Cipher(algorithms.ChaCha20(seed, b"\x00" * 16), None).encryptor()
    stream = enc.update(b"\x00" * nbytes)
    if cost is not None:
        cost.ops["prg_bytes"] += nbytes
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
    for u in ids:  # server broadcasts everyone else's keys
        costs[u - 1].bytes_down += (n - 1) * (ID + 2 * PK)

    # ---- Round 1: ShareKeys
    b_seed, inbox = {}, {u: {} for u in ids}  # inbox[v][u] = ciphertext from u to v
    for u in ids:
        cu = costs[u - 1]
        t0 = time.perf_counter()
        b_seed[u] = os.urandom(SEED)
        sh_s, sh_b = shamir.split(s_sk[u].private_bytes_raw(), n, t), shamir.split(b_seed[u], n, t)
        cu.ops["shamir_split_32B"] += 2
        for v in ids:
            if v == u:
                continue
            k = kdf(c_sk[u].exchange(c_pk[v]), b"enc")
            cu.ops["x25519_dh"] += 1
            cu.ops["kdf"] += 1
            nonce = os.urandom(NONCE)
            pt = u.to_bytes(ID, "big") + v.to_bytes(ID, "big") + sh_s[v] + sh_b[v]
            inbox[v][u] = (nonce, ChaCha20Poly1305(k).encrypt(nonce, pt, None))
            cu.ops["aead_enc"] += 1
            cu.bytes_up += ID + NONCE + SHARE_PT + TAG
        inbox[u][u] = (None, (sh_s[u], sh_b[u]))  # own shares stay local
        cu.seconds += time.perf_counter() - t0
    for v in ids:
        costs[v - 1].bytes_down += (n - 1) * (ID + NONCE + SHARE_PT + TAG)

    # ---- Round 2: MaskedInputCollection (dropped clients never send)
    masked = {}
    for u in survivors:
        cu = costs[u - 1]
        t0 = time.perf_counter()
        y = (inputs[u - 1].astype(np.uint64) + prg(b_seed[u], m, bits, cu)) % mod
        for v in ids:
            if v == u:
                continue
            seed = kdf(s_sk[u].exchange(s_pk[v]), b"mask")
            cu.ops["x25519_dh"] += 1
            cu.ops["kdf"] += 1
            p = prg(seed, m, bits, cu)
            y = (y + p) % mod if v > u else (y + mod - p) % mod
        cu.ops["mask_add_elems"] += m * n  # one add/sub per element per mask (self + n-1 peers)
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
                k = kdf(c_sk[u].exchange(c_pk[v]), b"enc")
                cu.ops["x25519_dh"] += 1
                cu.ops["kdf"] += 1
                pt = ChaCha20Poly1305(k).decrypt(nonce, ct, None)
                cu.ops["aead_dec"] += 1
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
        total = (total + mod - prg(b, m, bits)) % mod
    for v in dropped:
        sk_v = X25519PrivateKey.from_private_bytes(shamir.combine(dict(list(s_shares[v].items())[:t])))
        for u in survivors:
            p = prg(kdf(sk_v.exchange(s_pk[u]), b"mask"), m, bits)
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
