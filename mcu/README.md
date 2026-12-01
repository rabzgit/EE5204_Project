# EFR32xG24 port (if time allows)

Goal: replace the PC estimates with measured numbers. Nothing here is built yet.

## What to measure on the board
| Measure | How |
|---|---|
| Time per op (X25519 keygen/DH, AES-128/256 block, AES-GCM, one training step) | DWT cycle counter around each call |
| Energy per op / per round | Simplicity Studio Energy Profiler (AEM) on the dev kit |
| RAM / flash | Linker map (`.map`) of the client firmware |
| Bytes on air | Already exact from the simulator (`bytes_up/down_per_client_round`) |

Then: board cost per round = sum over ops of (`ops_*_per_client_round` from the sweep CSV x measured cost per op) + training steps x measured step cost.

## Things to check first (not verified yet)
- Exact part number on the lab kits, its RAM size, and which primitives the Secure Engine / crypto accelerator supports (X25519? AES-256? GCM?) via Simplicity SDK / PSA Crypto. The plot draws a 256 KB RAM line; confirm it against the actual part.
- Whether the H=64 full model fits. The simulator's RAM estimate already puts full fp32 + SecAgg above ~256 KB for larger H, while last-layer mode is far smaller.
- Lab access and license setup for Simplicity Studio, and how kits are issued.

## Firmware outline
1. Port `fedpriv/model.py` forward/backward to C (float or CMSIS-NN int8).
2. Client loop over UART/serial to the PC "server" running the Python sim, so the PC attacks real device updates.
3. SecAgg client: X25519 + HKDF + AES-CTR PRG + AES-GCM + GF(2^8) Shamir, all via PSA Crypto where possible.
