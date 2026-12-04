# Sweep report (uci_har)

48 runs, 16 configs, seeds per config: [3]

Configs that do NOT fit 256 KB RAM: 0

## Pareto front (fits on the board): lowest attack success for a given energy

|   hidden | mode       | quant   |   dp_sigma | dp_mode   |   group |   acc_final |   acc_drop |   best_reid_frac |   dp_epsilon |   mcu_energy_mJ |   mcu_ram_bytes |
|---------:|:-----------|:--------|-----------:|:----------|--------:|------------:|-----------:|-----------------:|-------------:|----------------:|----------------:|
|       32 | last_layer | int8    |          0 | local     |       5 |      0.8609 |        nan |           0.0033 |          inf |          3.5089 |            8136 |
|       32 | last_layer | int8    |          0 | local     |       5 |      0.8582 |        nan |           0      |          inf |          3.5596 |            8136 |

No config fits 256 KB with re-identification <= 0.1 and accuracy drop <= 0.05.

No config fits 256 KB with re-identification <= 0.01 and accuracy drop <= 0.05.

## No-defense baselines

| hidden   | mode   | quant   | dp_sigma   | dp_mode   | group   | acc_final   | acc_drop   | best_reid_frac   | dp_epsilon   | mcu_energy_mJ   | mcu_ram_bytes   |
|----------|--------|---------|------------|-----------|---------|-------------|------------|------------------|--------------|-----------------|-----------------|
