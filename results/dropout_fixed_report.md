# Sweep report (uci_har)

48 runs, 16 configs, seeds per config: [3]

Configs that do NOT fit 256 KB RAM: 0

## Pareto front (fits on the board): lowest attack success for a given energy

|   hidden | mode       | quant   |   dp_sigma | dp_mode   |   group |   dp_clip_mult |   acc_final |   acc_drop |   best_reid_frac |   dp_epsilon |   mcu_energy_mJ |   mcu_ram_bytes |
|---------:|:-----------|:--------|-----------:|:----------|--------:|---------------:|------------:|-----------:|-----------------:|-------------:|----------------:|----------------:|
|       32 | last_layer | int8    |          0 | local     |       5 |              1 |      0.8609 |    -0.0188 |           0.0725 |          inf |          3.5089 |            8136 |
|       32 | last_layer | int8    |          0 | local     |       5 |              1 |      0.8587 |    -0.0166 |           0.0586 |          inf |          3.6892 |            8136 |
|       32 | last_layer | int8    |          0 | local     |       5 |              1 |      0.8594 |    -0.0173 |           0.04   |          inf |          3.8384 |            8136 |
|       32 | last_layer | int8    |          0 | local     |      10 |              1 |      0.8602 |    -0.0181 |           0.0243 |          inf |          6.5254 |            9264 |
|       32 | last_layer | int8    |          0 | local     |      10 |              1 |      0.8579 |    -0.0158 |           0.0217 |          inf |          6.6224 |            9264 |
|       32 | last_layer | int8    |          0 | local     |      10 |              1 |      0.8583 |    -0.0162 |           0.0091 |          inf |          6.9423 |            9264 |

Cheapest config with re-identification <= 0.1: hidden=32, mode=last_layer, quant=int8, dp_sigma=0.0, dp_mode=local, group=5, dp_clip_mult=1.0 -> 3.51 mJ/round, acc 0.861 (drop -0.019 <= 0.05)

Cheapest config with re-identification <= 0.01: hidden=32, mode=last_layer, quant=int8, dp_sigma=0.0, dp_mode=local, group=10, dp_clip_mult=1.0 -> 6.94 mJ/round, acc 0.858 (drop -0.016 <= 0.05)

## No-defense baselines

| hidden   | mode   | quant   | dp_sigma   | dp_mode   | group   | dp_clip_mult   | acc_final   | acc_drop   | best_reid_frac   | dp_epsilon   | mcu_energy_mJ   | mcu_ram_bytes   |
|----------|--------|---------|------------|-----------|---------|----------------|-------------|------------|------------------|--------------|-----------------|-----------------|
