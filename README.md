# EE5204 / CS5803 Project — Privacy vs. Cost of Federated Learning on Microcontrollers

**Question:** how much privacy do DP and secure aggregation (SecAgg) actually buy against a curious FL server when clients are microcontroller-class (int8 updates, last-layer-only training, batch 1), and what does each defense cost on the device (RAM, energy, bytes)?

**Approach:** PC simulation of the full FL system + attacks, with device costs from the **real client firmware** compiled for the EFR32xG24 (Cortex-M33) and emulated instruction by instruction. A run on the physical board is planned later to replace the cycle estimates with measured ones.

## What's here

| Part | File | What it does |
|---|---|---|
| Data | `fedpriv/data.py` | UCI HAR: each volunteer = one FL client (natural non-IID). Official split: 21 train subjects, of which 1 is the server's public data and 20 are FL clients; the 9 test subjects form the test set. Synthetic stand-in for smoke tests. |
| Model | `fedpriv/model.py` | 561 → H → 6 MLP in numpy, manual backprop (same math as the C client). |
| MCU-style updates | `fedpriv/quant.py`, `fl.py` | int8 updates with a common server-set scale, last-layer-only mode, batch size, local steps. |
| Defense 1: DP | `fedpriv/dp.py` | Client-level clip + Gaussian noise, RDP accountant → ε at δ=1e-5. **Local** (each client adds σ) or **distributed** (σ/√n per client inside a SecAgg group of n). |
| Defense 2: SecAgg | `fedpriv/secagg.py`, `shamir.py` | Bonawitz et al. (CCS 2017) semi-honest protocol with the firmware's cipher suite: X25519, BLAKE2b KDF, ChaCha20 PRG masks, ChaCha20-Poly1305 for Shamir shares (GF(2⁸)), dropout recovery. Counts every client op and byte. |
| Attacks | `fedpriv/attacks.py`, `attack_ig.py` | (1) label leakage (iDLG for 1 sample, LLG-style label **counts** for sums); (2) analytic FC-layer reconstruction; (3) **Inverting Gradients** optimization attack (jax), stronger on sums/noise. In last-layer mode: recover hidden features, invert the frozen layer 1. |
| FL loop | `fedpriv/fl.py` | FedAvg (150 rounds in the sweeps, 10 clients per round, lr 0.05); the server attacks what it sees (updates or SecAgg group sums) in the first 20 rounds. |
| Device cost | `mcu/`, `fedpriv/energy.py` | C client (training step, DP, int8 encode, SecAgg client) + Monocypher, compiled with arm-none-eabi-gcc; RAM from the ELF + stack high-water mark; cycles from Unicorn emulation; energy = cycles × datasheet current + radio airtime × TX/RX current. See `mcu/README.md`. |
| Sweep + analysis | `experiments/` | Presets over the knobs → CSV → seed means, Pareto front, report, plot. |

### Knobs → measures

- **3 main knobs:** DP noise `--sigma`, SecAgg group size `--group` (1 = off), model size `--hidden`.
- **MCU-style updates:** `--mode full|last_layer`, `--quant fp32|int8`, `--batch` (default 1).
- **Extra axes:** `--dp-mode local|distributed`, `--dropout` (SecAgg client dropout), `--local-steps`, `--phy ieee802154|ble_1m`.
- **5 measures (CSV columns):**

| Measure | Columns |
|---|---|
| Attack success | `best_reid_frac` (share of the client's records re-identified by the best attack), `attack_*` (analytic), `ig_*` (Inverting Gradients), `label_acc` |
| Accuracy | `acc_final` (+ `acc_drop` vs. no defense, in the analysis) |
| RAM | `mcu_ram_bytes` (measured: static + stack HWM), `mcu_fits_256KB`, `mcu_flash_bytes` |
| Energy | `mcu_energy_mJ` = `mcu_cpu_mJ` + `mcu_tx_mJ` + `mcu_rx_mJ`, `mcu_cpu_s_39MHz` |
| Bytes | `bytes_up_per_client_round`, `bytes_down_per_client_round` |

Also: `dp_epsilon`, `dp_epsilon_if_secagg_broken` (distributed DP), `ops_*_per_client_round`, `diverged_at_round`.

## Run it

```bash
pip install -r requirements.txt          # numpy, pandas, matplotlib, jax, cryptography, pytest (+ unicorn/capstone/pyelftools)
python -m pytest -q tests                # 26 tests (4 of them check C firmware vs Python), ~5 s. Firmware tests skip if arm-none-eabi-gcc is missing.

# 1) download UCI HAR (~60 MB) from archive.ics.uci.edu into ./data
python -m fedpriv.data --data-dir data

# 2) smoke test on synthetic data (~15 s)
python experiments/run_sweep.py --preset smoke
python experiments/analyze.py results/smoke_synthetic_*.csv

# 3) the experiments (UCI HAR, 3 seeds)
python experiments/run_sweep.py --preset main       --dataset uci_har --seeds 3   # 240 runs/seed
python experiments/run_sweep.py --preset dpmode     --dataset uci_har --seeds 3
python experiments/run_sweep.py --preset dropout    --dataset uci_har --seeds 3
python experiments/run_sweep.py --preset localsteps --dataset uci_har --seeds 3
python experiments/analyze.py results/main_uci_har_*.csv   # -> _summary.csv, _report.md, _map.png

# 4) final results: rerun last-layer and DP configs (DP at clip multipliers 1, 3, 10)
python experiments/run_fixed.py                            # -> results/*_fixed*
```

`run_fixed.py` reads the original CSVs by the file names listed in `ORIGINALS` (edit these if you regenerate them) and skips any `*_fixed.csv` that already exists.

- `mcu/costs.json` (device costs) is committed, so steps 1–3 do **not** need the ARM toolchain.
- To regenerate it: `apt install gcc-arm-none-eabi` then `python mcu/measure.py` (~75 s).
- The IG attack dominates run time. `--attack analytic` or `--ig-max-obs 5` makes sweeps much faster.

## Threat model and assumptions

- **Server is honest-but-curious.** It follows the protocol but attacks what it receives.
- **The server holds a small public dataset** (one held-out HAR subject). It uses it to:
  - pretrain the model (and freeze layer 1 in last-layer mode),
  - set the int8 range and DP clip (70/30 split, so calibration data ≠ pretraining data; clip fixed after round 0),
  - act as the attacker's prior (the input prior uses 100% of this subject).
- **Attack scope:** only the first 20 rounds are attacked. Inverting Gradients runs on 20 sampled observations per run, and `best_reid_frac` is averaged over those 20.
- **Candidate pool:** re-identification matches against the clients' real training records.
- **DP ε is conservative.** No subsampling amplification; counts the client's max participation. Local DP gives very large ε at noise levels that already stop the attack. That gap is a finding, not something to hide.
- **Distributed DP** is only private if SecAgg holds: `dp_epsilon_if_secagg_broken` shows ε if the server sees one client's update.
- **SecAgg simplifications:** semi-honest only (no signatures / consistency round); c-key DH recomputed in the unmasking round instead of cached (saves RAM, costs n−1 extra DH ops).
- **Device-cost assumptions** (details in `mcu/README.md`):
  - Cycles are an **estimate** from the exact instruction stream + a simple M33 timing model.
  - Crypto is in software (Monocypher). The xG24's Secure Engine would be faster → crypto cost is an **upper bound**.
  - Radio energy counts only airtime × TX/RX current (no idle listening, retries, MAC/ACK) → **lower bound**.
  - 3.0 V supply is an assumption. RAM excludes the radio stack / RTOS.

## Results (UCI HAR, 3-seed means)

All numbers come from `results/*_fixed*`. Energy is estimated, not measured. `last_layer`/`int8` throughout.

| Setup | RAM (KB) | Energy (mJ/round) | Accuracy (%) | Re-ID (%) |
|---|---|---|---|---|
| H=16, no defense | 5.4 | 0.30 | 83.7 | 55.0 |
| H=16, local DP σ=0.10, clip ×3 | 5.4 | 0.31 | 79.9 | 0.0 |
| H=32, no defense | 6.2 | 0.58 | 84.2 | 45.0 |
| H=32, 10 local steps | 6.2 | 0.78 | 86.9 | 1.7 |
| H=32, SecAgg 5 + distributed DP σ=0.01, clip ×1 | 8.1 | 3.85 | 81.7 | 0.0 |
| H=32, SecAgg 5 + 5 local steps | 8.1 | 3.93 | 87.0 | 0.4 |

- Pretraining only (no FL rounds) already gives 78.2% (H=16) and 81.2% (H=32), so compare accuracies against these.
- Without DP, activity-label counting stays at 60-100%. DP noise lowers it.
- Formal DP bounds stay very large (e.g. ε = 4,693 at σ=0.10, δ=1e-5).

## Limitations

- The attacker's candidate pool contains the clients' real records.
- Only 20 observations per run count towards the main re-identification score.
- Attacks are not tailored to multiple local steps.
- Cycles and energy are emulated, not measured on a board.

## Status (4 Dec 2026)

**Done**
- PC simulator: both defenses (incl. distributed DP and dropouts), three attacks (incl. IG), label-count leakage.
- C client firmware + emulation-based RAM / cycle / energy model for every config.
- Sweep presets, analysis (seed mean ± std, Pareto front, accuracy-constrained "cheapest private config"), plot.
- 26 tests: SecAgg correctness with dropouts, Shamir, exact reconstruction and label leakage at batch 1, IG inversion, label counts, int8 bound, DP clip, distributed-DP noise, radio-energy formula, C vs Python equivalence (PRG, KDF, Shamir, training step), end-to-end smoke.
- Four UCI HAR sweeps with 3 seeds (2,256 runs): main, dpmode, dropout, localsteps.

**Measured device facts (dataset-independent)**
- Full-model training fits 256 KB RAM only for H ≤ 32 (H=64: ~296 KB, H=128: ~588 KB).
- Last-layer mode needs ≤ 14 KB RAM at every H (frozen layer 1 lives in flash).
- One X25519 op ≈ 1.71 M cycles (~44 ms at 39 MHz) in software; SecAgg cost is dominated by these.

**Next**
1. Attack every observation, use a candidate pool without the clients' records, and add chance-level baselines.
2. Design attacks for multiple local steps.
3. Board run (`mcu/README.md`): replace estimated cycles with DWT counts and energy with the Energy Profiler; try the Secure Engine for X25519 / ChaCha.
