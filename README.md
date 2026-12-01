# EE5204 / CS5803 Project — Privacy vs. Cost of Federated Learning on Microcontrollers

**Question:** how much privacy do DP and secure aggregation (SecAgg) actually buy against a curious FL server when clients are microcontroller-class (int8 updates, last-layer-only training, batch 1), and what does each defense cost on the device?

**Plan:** PC simulation first (this repo), then a final run on a Silicon Labs EFR32xG24 if time allows.

## What's here

| Part | File | What it does |
|---|---|---|
| Data | `fedpriv/data.py` | UCI HAR: each of the 30 volunteers = one FL client (natural non-IID). 21 train subjects are clients, 1 is the server's public data, 9 test subjects = global test set. Synthetic stand-in for smoke tests. |
| Model | `fedpriv/model.py` | 561 → H → 6 MLP in plain numpy with manual backprop (ports 1:1 to C). |
| MCU-style updates | `fedpriv/quant.py`, `fl.py` | int8 updates with a common server-set scale (needed for SecAgg), last-layer-only mode, batch size, local steps. |
| Defense 1: DP | `fedpriv/dp.py` | Client-level clip + Gaussian noise; RDP accountant → ε at δ=1e-5. |
| Defense 2: SecAgg | `fedpriv/secagg.py`, `shamir.py` | Bonawitz et al. (CCS 2017) semi-honest protocol: X25519, AES-GCM-encrypted Shamir shares (GF(2⁸)), AES-CTR masks, dropout recovery. Counts every client op and byte. |
| Attacks | `fedpriv/attacks.py` | Label leakage (iDLG) + analytic input reconstruction from FC-layer gradients. In last-layer mode: recover hidden features, then invert the frozen first layer. |
| FL loop | `fedpriv/fl.py` | FedAvg; server attacks exactly what it sees (each update, or each SecAgg group sum). |
| Costs | `fedpriv/costs.py` | Upload/download bytes, RAM estimate, training MACs, crypto op counts. |
| Sweep + plot | `experiments/` | Grid over the knobs → CSV → privacy-vs-cost map. |

### Knobs → measures

- **Knobs:** DP noise `--sigma`, SecAgg group size `--group` (1 = off), model size `--hidden`; plus `--mode full|last_layer`, `--quant fp32|int8`, `--batch`, `--local-steps`, `--dropout`.
- **Measures (CSV columns):**
  - Attack success: `attack_reid` (reconstruction's nearest neighbour in the client data is the true record), `attack_cos`, `attack_mse`, `label_leak_acc`.
  - Accuracy: `acc_final`.
  - Bytes: `bytes_up_per_client_round`, `bytes_down_per_client_round`.
  - RAM: `ram_est_bytes` (estimate).
  - Compute: `train_macs_per_step`, `ops_*_per_client_round` (X25519, AES blocks, GCM, Shamir).
  - Energy: `energy_mJ` = NaN on PC. It needs the board.
  - Also: `dp_epsilon`.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                                     # 16 tests, <1 s

# 1) download UCI HAR (~60 MB) from archive.ics.uci.edu into ./data
python -m fedpriv.data --data-dir data

# 2) smoke test on synthetic data (~5 s)
python experiments/run_sweep.py --dataset synthetic --quick

# 3) real sweep (default grid = 3 widths x 2 modes x 2 quant x 5 sigma x 3 groups = 180 runs/seed)
python experiments/run_sweep.py --dataset uci_har --seeds 3
python experiments/plot_map.py results/sweep_uci_har_<timestamp>.csv
```

Single run from Python:

```python
from fedpriv.data import load
from fedpriv.fl import Config, run
r = run(Config(dataset="uci_har", mode="last_layer", quant="int8", dp_sigma=0.03, group=5), load("uci_har"), verbose=True)
```

## Threat model and assumptions

- **Server is honest-but-curious.** It follows the protocol but attacks what it receives.
- **The server holds a small public dataset** (one held-out HAR subject). It uses it to:
  - pretrain the model (and freeze layer 1 in last-layer mode),
  - set the int8 range and DP clip (70/30 split, so calibration data ≠ pretraining data),
  - act as the attacker's prior.
- **Attacks are analytic only.** They are exact for batch 1 / 1 local step with no defense, and degrade with noise, aggregation or multiple steps. An optimization-based attack (DLG / Inverting Gradients) is **not yet implemented**. It may beat the analytic one against noisy or aggregated updates, so the current numbers are a **lower bound** on leakage.
- **DP ε is conservative.** It assumes no subsampling amplification and counts the client's max participation count. Local DP gives very large ε at noise levels that already stop the attack. That gap is worth reporting, not hiding.
- **SecAgg simplifications:**
  - no signatures / round-4 consistency check (those belong to the active-adversary variant),
  - c-key DH is recomputed in the unmasking round instead of cached (saves RAM, costs n−1 extra DH ops).

## Status (1 Dec 2026)

**Done**
- PC simulator, both defenses, both attacks, sweep and plot.
- 16 unit tests, covering:
  - SecAgg sum is correct with and without dropouts,
  - Shamir threshold,
  - exact reconstruction / label leakage at batch 1,
  - int8 error bound,
  - DP clip,
  - an end-to-end smoke test.

**Verified on synthetic data only**
- Synthetic data does not stand in for results. The UCI site is blocked from the sandbox this was built in, so:
  - the download step is untested,
  - no UCI HAR numbers exist yet.
- Run step 1 first and report any error.

**Next**
1. Run the real sweep on UCI HAR (3 seeds) and sanity-check the numbers.
2. Add an optimization-based attack (DLG/IG) so leakage under DP/SecAgg isn't underestimated.
3. Distributed DP: noise σ/√n per client inside SecAgg groups (same total noise, less accuracy loss).
4. Board port (`mcu/README.md`): measure per-op cycles/energy for X25519, AES and training steps on the EFR32xG24, then turn the op counts above into time and energy.
