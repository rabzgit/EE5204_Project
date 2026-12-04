# Sweep report (uci_har)

720 runs, 240 configs, seeds per config: [3]

Configs that do NOT fit 256 KB RAM: 60

## Pareto front (fits on the board): lowest attack success for a given energy

|   hidden | mode       | quant   |   dp_sigma | dp_mode   |   group |   acc_final |   acc_drop |   best_reid_frac |   dp_epsilon |   mcu_energy_mJ |   mcu_ram_bytes |
|---------:|:-----------|:--------|-----------:|:----------|--------:|------------:|-----------:|-----------------:|-------------:|----------------:|----------------:|
|       16 | last_layer | int8    |          0 | local     |       1 |       0.837 |          0 |                0 |          inf |          0.3021 |            5396 |

Cheapest config with re-identification <= 0.1: hidden=16, mode=last_layer, quant=int8, dp_sigma=0.0, dp_mode=local, group=1 -> 0.30 mJ/round, acc 0.837 (drop 0.000 <= 0.05)

Cheapest config with re-identification <= 0.01: hidden=16, mode=last_layer, quant=int8, dp_sigma=0.0, dp_mode=local, group=1 -> 0.30 mJ/round, acc 0.837 (drop 0.000 <= 0.05)

## No-defense baselines

|   hidden | mode       | quant   |   dp_sigma | dp_mode   |   group |   acc_final |   acc_drop |   best_reid_frac |   dp_epsilon |   mcu_energy_mJ |   mcu_ram_bytes |
|---------:|:-----------|:--------|-----------:|:----------|--------:|------------:|-----------:|-----------------:|-------------:|----------------:|----------------:|
|       16 | full       | fp32    |          0 | local     |       1 |      0.8081 |          0 |           1      |          inf |         40.4652 |           77460 |
|       16 | full       | int8    |          0 | local     |       1 |      0.7106 |          0 |           0.8833 |          inf |         25.5097 |           77460 |
|       16 | last_layer | fp32    |          0 | local     |       1 |      0.8498 |          0 |           0      |          inf |          0.4728 |            5396 |
|       16 | last_layer | int8    |          0 | local     |       1 |      0.837  |          0 |           0      |          inf |          0.3021 |            5396 |
|       32 | full       | fp32    |          0 | local     |       1 |      0.8562 |          0 |           1      |          inf |         80.8901 |          150356 |
|       32 | full       | int8    |          0 | local     |       1 |      0.8593 |          0 |           0.8333 |          inf |         50.9862 |          150356 |
|       32 | last_layer | fp32    |          0 | local     |       1 |      0.8488 |          0 |           0      |          inf |          0.9057 |            6228 |
|       32 | last_layer | int8    |          0 | local     |       1 |      0.8421 |          0 |           0      |          inf |          0.581  |            6228 |
|       64 | full       | fp32    |          0 | local     |       1 |      0.7644 |          0 |           1      |          inf |        161.756  |          296148 |
|       64 | full       | int8    |          0 | local     |       1 |      0.7958 |          0 |           0.9    |          inf |        101.963  |          296148 |
|       64 | last_layer | fp32    |          0 | local     |       1 |      0.8516 |          0 |           0      |          inf |          1.788  |            7892 |
|       64 | last_layer | int8    |          0 | local     |       1 |      0.8336 |          0 |           0      |          inf |          1.1472 |            7892 |
|      128 | full       | fp32    |          0 | local     |       1 |      0.8612 |          0 |           1      |          inf |        323.495  |          587732 |
|      128 | full       | int8    |          0 | local     |       1 |      0.8362 |          0 |           0.8    |          inf |        203.895  |          587732 |
|      128 | last_layer | fp32    |          0 | local     |       1 |      0.8637 |          0 |           0.0167 |          inf |          3.5361 |           11220 |
|      128 | last_layer | int8    |          0 | local     |       1 |      0.867  |          0 |           0.0167 |          inf |          2.2632 |           11220 |
