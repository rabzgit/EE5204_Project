# Sweep report (uci_har)

96 runs, 32 configs, seeds per config: [3]

Configs that do NOT fit 256 KB RAM: 0

## Pareto front (fits on the board): lowest attack success for a given energy

|   hidden | mode       | quant   |   dp_sigma | dp_mode     |   group |   acc_final |   acc_drop |   best_reid_frac |   dp_epsilon |   mcu_energy_mJ |   mcu_ram_bytes |
|---------:|:-----------|:--------|-----------:|:------------|--------:|------------:|-----------:|-----------------:|-------------:|----------------:|----------------:|
|       32 | last_layer | int8    |       0.01 | distributed |       5 |      0.8166 |        nan |                0 |       440501 |          3.8465 |            8136 |

No config fits 256 KB with re-identification <= 0.1 and accuracy drop <= 0.05.

No config fits 256 KB with re-identification <= 0.01 and accuracy drop <= 0.05.

## No-defense baselines

| hidden   | mode   | quant   | dp_sigma   | dp_mode   | group   | acc_final   | acc_drop   | best_reid_frac   | dp_epsilon   | mcu_energy_mJ   | mcu_ram_bytes   |
|----------|--------|---------|------------|-----------|---------|-------------|------------|------------------|--------------|-----------------|-----------------|
