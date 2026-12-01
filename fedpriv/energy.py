"""Per-client, per-round energy and RAM for the EFR32xG24, from:
  (a) operation counts produced by the simulator (fl.py / secagg.py), and
  (b) per-operation cycle counts + real RAM/flash measured on the compiled C client
      (mcu/measure.py -> mcu/costs.json, emulated Cortex-M33), and
  (c) datasheet currents.

Datasheet figures (Silicon Labs EFR32MG24 product pages / data sheet, checked 1 Dec 2026):
  * 33.4 uA/MHz in active mode (EM0) at 39.0 MHz
  * TX current 5.0 mA @ 0 dBm, 19.1 mA @ 10 dBm;  RX current 4.4 mA (1 Mbps GFSK), 5.1 mA (250 kbps O-QPSK)
  * Dev kit xG24-DK2601B = EFR32MG24B310F1536IM48: 78 MHz Cortex-M33, 1536 KB flash, 256 KB RAM
ASSUMPTIONS (flagged, to be replaced by Energy Profiler measurements on the board):
  * supply 3.0 V (the datasheet's test condition is to be confirmed in its electrical tables);
  * CPU energy = cycles x 33.4 uA/MHz x V, i.e. ~100 pJ/cycle regardless of clock;
  * cycles are the emulator's ESTIMATE (instruction counts are exact; timing model is approximate);
  * crypto in software (Monocypher). The xG24 has AES/ECC hardware, so this is an upper bound for
    crypto; X25519 hardware support on this part is not verified;
  * radio = airtime x current x V with PHY/MAC framing only: no ACKs, CSMA back-off, retries or
    radio start-up, so radio energy is a LOWER bound.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

CPU_UA_PER_MHZ = 33.4
VDD = 3.0
F_MHZ = 39.0
J_PER_CYCLE = CPU_UA_PER_MHZ * 1e-6 * VDD / 1e6   # ~1.0e-10 J

PHY = {
    # rate bps, max payload per frame (B), per-frame overhead (B), TX mA by dBm, RX mA
    "ieee802154": {"rate": 250e3, "payload": 116, "overhead": 6 + 11, "tx_mA": {0: 5.0, 10: 19.1}, "rx_mA": 5.1},
    "ble_1m": {"rate": 1e6, "payload": 247, "overhead": 10 + 4, "tx_mA": {0: 5.0, 10: 19.1}, "rx_mA": 4.4},
}

_COSTS = None
COSTS_PATH = os.path.join(os.path.dirname(__file__), "..", "mcu", "costs.json")


def load_costs(path: str = COSTS_PATH) -> dict | None:
    global _COSTS
    if _COSTS is None and os.path.exists(path):
        with open(path) as f:
            _COSTS = json.load(f)
    return _COSTS


def radio_mJ(nbytes: float, phy: str, tx: bool, dbm: int = 0) -> float:
    p = PHY[phy]
    frames = math.ceil(nbytes / p["payload"]) if nbytes > 0 else 0
    air_s = (nbytes + frames * p["overhead"]) * 8 / p["rate"]
    mA = p["tx_mA"][dbm] if tx else p["rx_mA"]
    return air_s * mA * 1e-3 * VDD * 1e3


def _p_train(h: int, mode: str) -> int:
    return (6 * h + 6) if mode == "last_layer" else (h * 561 + h + 6 * h + 6)


def _config_entry(costs, mode, quant, h, g):
    key = f"{mode}|{quant}|{h}|{g}"
    return costs["configs"].get(key)


def _interp_op(costs, mode, quant, h, op):
    """Cycles of a per-config op; linear in trainable params between measured widths."""
    pts = sorted({int(k.split("|")[2]) for k in costs["configs"] if k.startswith(f"{mode}|{quant}|")})
    if not pts:
        return float("nan")
    ys = []
    for hh in pts:
        e = _config_entry(costs, mode, quant, hh, 1) or next(
            v for k, v in costs["configs"].items() if k.startswith(f"{mode}|{quant}|{hh}|"))
        ys.append(e["ops"][op]["cycles"])
    xs = [_p_train(hh, mode) for hh in pts]
    return float(np.interp(_p_train(h, mode), xs, ys))


def client_round(cfg, ops: dict, bytes_up: float, bytes_down: float, phy: str = "ieee802154", dbm: int = 0) -> dict:
    """ops: average per-client-per-round op counts from the simulator."""
    costs = load_costs()
    nan = float("nan")
    out = {k: nan for k in ("cyc_train", "cyc_dp", "cyc_encode", "cyc_secagg", "cpu_mJ", "tx_mJ", "rx_mJ",
                            "energy_mJ", "cpu_s_39MHz", "ram_bytes", "flash_bytes", "fits_256KB")}
    out["tx_mJ"] = radio_mJ(bytes_up, phy, True, dbm)
    out["rx_mJ"] = radio_mJ(bytes_down, phy, False)
    if costs is None:
        return out
    u = costs["unit"]
    out["cyc_train"] = _interp_op(costs, cfg.mode, cfg.quant, cfg.hidden, "train_step") * cfg.local_steps * cfg.batch
    out["cyc_dp"] = _interp_op(costs, cfg.mode, cfg.quant, cfg.hidden, "dp_clip_noise") if cfg.dp_sigma > 0 else 0.0
    needs_encode = cfg.quant == "int8" or cfg.group > 1
    out["cyc_encode"] = _interp_op(costs, cfg.mode, cfg.quant, cfg.hidden, "encode") if needs_encode else 0.0
    sa = 0.0
    if cfg.group > 1:
        bits = 16 if cfg.quant == "int8" else 32
        n, t = cfg.group, cfg.group // 2 + 1
        sh = u["shamir_split_32B"]["cycles"]
        per = {"x25519_keygen": u["x25519_keygen"]["cycles"], "x25519_dh": u["x25519_dh"]["cycles"],
               "kdf": u["kdf"]["cycles"], "aead_enc": u["aead_enc"]["cycles"], "aead_dec": u["aead_dec"]["cycles"],
               "prg_bytes": u["prg_per_byte"]["cycles"],
               "mask_add_elems": u.get(f"mask_add_u{bits}_per_elem", {}).get("cycles", 0.0),
               "shamir_split_32B": sh["a"] + sh["b_per_n_tminus1"] * n * (t - 1)}
        sa = sum(ops.get(k, 0.0) * c for k, c in per.items())
    out["cyc_secagg"] = sa
    cyc = out["cyc_train"] + out["cyc_dp"] + out["cyc_encode"] + sa
    out["cpu_mJ"] = cyc * J_PER_CYCLE * 1e3
    out["cpu_s_39MHz"] = cyc / (F_MHZ * 1e6)
    out["energy_mJ"] = out["cpu_mJ"] + out["tx_mJ"] + out["rx_mJ"]
    e = _config_entry(costs, cfg.mode, cfg.quant, cfg.hidden, cfg.group)
    if e is not None:
        out["ram_bytes"], out["flash_bytes"] = e["ram_total"], e["flash"]
        out["fits_256KB"] = bool(e["fits_ram"] and e["fits_flash"])
    return out
