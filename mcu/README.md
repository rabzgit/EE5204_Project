# Device cost without the board: firmware + emulation

The FL client is written in C (`firmware/`), compiled for the EFR32xG24's Cortex-M33, and run instruction by instruction in an emulator. This gives **real RAM/flash** and **estimated cycles/energy** for every config, before touching hardware.

## What's built

| File | What it is |
|---|---|
| `firmware/fl_client.c/.h` | Training step (forward, softmax, backprop, SGD, update accumulation), DP clip + Gaussian noise (Box-Muller from a ChaCha20 DRBG), int8 / fixed-point encode, SecAgg client rounds 0–3. Compile-time config: `HIDDEN`, `LAST_LAYER`, `QUANT_INT8`, `GROUP`. |
| `firmware/weights.c` | Frozen layer-1 weights as `const` (→ flash) in last-layer mode. Separate file so the compiler can't fold them. |
| `firmware/shamir.c/.h` | GF(2⁸) Shamir split of a 32-byte secret. |
| `firmware/monocypher/` | Monocypher 4.0.2: X25519, BLAKE2b, ChaCha20, ChaCha20-Poly1305. |
| `firmware/bench.c` | Entry points the emulator calls (one per op / round). |
| `measure.py` | Builds each config, reads sizes from the ELF, emulates each entry point, writes `costs.json`. |
| `costs.json` | Committed output. `fedpriv/energy.py` reads it. |

Target in `costs.json`: EFR32MG24B310F1536IM48 (xG24-DK2601B), 256 KB RAM, 1536 KB flash. **Not yet checked against the lab kits' exact part.**

## Method

- **Compiler:** arm-none-eabi-gcc 13.2, `-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -O2`.
- **RAM (measured):** `.data + .bss` from the ELF + stack high-water mark (stack pre-filled with 0xA5, scanned after each entry point). Includes ~0.9 KB of benchmark scratch buffers.
- **Flash (measured):** `.text + .rodata + .data` from the ELF.
- **Instructions (exact):** Unicorn emulates the M33 binary; capstone decodes every executed basic block.
- **Cycles (estimate):** 1 cycle/instruction, +1 for loads, ~14 for `vdiv`/`vsqrt`, 3 for `vfma`, ~6 for integer divide, 1+n for `ldm`/`pop`/`push`, +1 per taken branch. No wait states or cache effects.
- **Energy (estimate):**
  - CPU: cycles × 33.4 µA/MHz × 3.0 V ≈ 100 pJ/cycle (EFR32MG24 datasheet, EM0 active current; 3.0 V supply assumed).
  - Radio: airtime × current × 3.0 V. 802.15.4 (250 kbps, 116 B payload + 17 B overhead per frame) or BLE 1M (247 B + 14 B). TX 5.0 mA @ 0 dBm / 19.1 mA @ 10 dBm, RX 5.1 / 4.4 mA (datasheet).
- **Checked:** the per-op model matches emulated full SecAgg rounds within 0–4%. `tests/test_firmware.py` checks C = Python for PRG, KDF, Shamir and the training step.

## Key numbers (from `costs.json`)

| Op / config | Cycles | RAM |
|---|---|---|
| X25519 keygen or DH | 1.71 M | 0.8 KB stack |
| KDF (BLAKE2b) | 7.7 k | |
| AEAD encrypt (one share) | 10.0 k | |
| ChaCha20 PRG | 36 / byte | |
| Full model, H=16 / 32 / 64 / 128 | | 76 / 147 / 289 / 574 KB |
| Last layer, H=16 / 128 (int8, SecAgg 5) | | 7.1 / 12.8 KB (flash 68 / 314 KB) |

## Limits (say these in the paper)

- Cycles are not measured. Replace with `DWT->CYCCNT` on the board.
- Software crypto → **upper bound**. The Secure Engine (PSA Crypto) may accelerate X25519 / ChaCha20; not tested.
- Radio energy → **lower bound** (no idle listening, retries, ACKs, connection events).
- RAM is the FL client only; the BLE/Thread stack and RTOS need more.

## Board run (deferred)

1. Flash the same `fl_client.c` with `bench.c` entry points; time each with `DWT->CYCCNT`.
2. Measure energy per op with the Simplicity Studio Energy Profiler; compare to `costs.json`.
3. Swap Monocypher for PSA Crypto (Secure Engine) and re-measure X25519.
4. Check: exact part on the lab kits, Simplicity Studio licence / kit access.
