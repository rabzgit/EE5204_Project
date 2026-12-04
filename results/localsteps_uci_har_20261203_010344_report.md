# Sweep report (uci_har)

48 runs, 16 configs, seeds per config: [3]

Configs that do NOT fit 256 KB RAM: 0

## Pareto front (fits on the board): lowest attack success for a given energy

|   hidden | mode       | quant   |   dp_sigma | dp_mode   |   group |   acc_final |   acc_drop |   best_reid_frac |   dp_epsilon |   mcu_energy_mJ |   mcu_ram_bytes |
|---------:|:-----------|:--------|-----------:|:----------|--------:|------------:|-----------:|-----------------:|-------------:|----------------:|----------------:|
|       32 | last_layer | int8    |          0 | local     |       1 |      0.8421 |     0.0135 |                0 |          inf |           0.581 |            6228 |

Cheapest config with re-identification <= 0.1: hidden=32, mode=last_layer, quant=int8, dp_sigma=0.0, dp_mode=local, group=1 -> 0.58 mJ/round, acc 0.842 (drop 0.014 <= 0.05)

Cheapest config with re-identification <= 0.01: hidden=32, mode=last_layer, quant=int8, dp_sigma=0.0, dp_mode=local, group=1 -> 0.58 mJ/round, acc 0.842 (drop 0.014 <= 0.05)

## No-defense baselines

|   hidden | mode       | quant   |   dp_sigma | dp_mode   |   group |   acc_final |   acc_drop |   best_reid_frac |   dp_epsilon |   mcu_energy_mJ |   mcu_ram_bytes |
|---------:|:-----------|:--------|-----------:|:----------|--------:|------------:|-----------:|-----------------:|-------------:|----------------:|----------------:|
|       32 | full       | int8    |          0 | local     |       1 |      0.8593 |    -0.0024 |           0.8333 |          inf |         50.9862 |          150356 |
|       32 | full       | int8    |          0 | local     |       1 |      0.8613 |    -0.0045 |           0.625  |          inf |         51.0242 |          150356 |
|       32 | full       | int8    |          0 | local     |       1 |      0.8639 |    -0.0071 |           0.3133 |          inf |         51.1383 |          150356 |
|       32 | full       | int8    |          0 | local     |       1 |      0.8429 |     0.014  |           0.1617 |          inf |         51.3285 |          150356 |
|       32 | last_layer | int8    |          0 | local     |       1 |      0.8421 |     0.0135 |           0      |          inf |          0.581  |            6228 |
|       32 | last_layer | int8    |          0 | local     |       1 |      0.8491 |     0.0065 |           0      |          inf |          0.6034 |            6228 |
|       32 | last_layer | int8    |          0 | local     |       1 |      0.8628 |    -0.0072 |           0      |          inf |          0.6705 |            6228 |
|       32 | last_layer | int8    |          0 | local     |       1 |      0.8686 |    -0.0129 |           0      |          inf |          0.7824 |            6228 |
