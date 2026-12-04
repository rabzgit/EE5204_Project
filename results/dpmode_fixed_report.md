# Sweep report (uci_har)

288 runs, 96 configs, seeds per config: [3]

Configs that do NOT fit 256 KB RAM: 0

## Pareto front (fits on the board): lowest attack success for a given energy

|   hidden | mode       | quant   |   dp_sigma | dp_mode     |   group |   dp_clip_mult |   acc_final |   acc_drop |   best_reid_frac |   dp_epsilon |   mcu_energy_mJ |   mcu_ram_bytes |
|---------:|:-----------|:--------|-----------:|:------------|--------:|---------------:|------------:|-----------:|-----------------:|-------------:|----------------:|----------------:|
|       32 | last_layer | int8    |       0.01 | distributed |       5 |              1 |      0.8166 |     0.0254 |                0 |       440501 |          3.8465 |            8136 |

Cheapest config with re-identification <= 0.1: hidden=32, mode=last_layer, quant=int8, dp_sigma=0.01, dp_mode=local, group=5, dp_clip_mult=1.0 -> 3.85 mJ/round, acc 0.817 (drop 0.025 <= 0.05)

Cheapest config with re-identification <= 0.01: hidden=32, mode=last_layer, quant=int8, dp_sigma=0.01, dp_mode=distributed, group=5, dp_clip_mult=1.0 -> 3.85 mJ/round, acc 0.817 (drop 0.025 <= 0.05)

## No-defense baselines

| hidden   | mode   | quant   | dp_sigma   | dp_mode   | group   | dp_clip_mult   | acc_final   | acc_drop   | best_reid_frac   | dp_epsilon   | mcu_energy_mJ   | mcu_ram_bytes   |
|----------|--------|---------|------------|-----------|---------|----------------|-------------|------------|------------------|--------------|-----------------|-----------------|
