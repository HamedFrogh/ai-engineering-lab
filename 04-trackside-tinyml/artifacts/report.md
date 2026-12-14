# Trackside build report

| Metric | Value |
|---|---|
| Parameters | 852 |
| Multiply-accumulates per inference | 26,064 |
| Flash (weights, biases, multipliers) | 1,081 bytes |
| RAM (activation arena) | 960 bytes |
| Latency estimate (not measured) | 1.67 ms at 125 MHz |
| Float accuracy | 96.85% |
| Int8 accuracy | 96.45% |
| Int8 agrees with float | 99.05% |
| C engine logits identical to Python int8 reference | 100.00% of 2000 |
| Train events detected | 102/102 (100.0%) |
| False train alarms | 0 in 1.0 h (0.0/h) |
| Median alarm delay after a train starts | 1.19 s |

Per-class recall (int8): quiet 98.8%, train 99.4%, vehicle 93.4%, work 94.2%

Confusion matrix (int8, rows = truth, columns = predicted):

| | quiet | train | vehicle | work |
|---|---|---|---|---|
| **quiet** | 494 | 0 | 6 | 0 |
| **train** | 2 | 497 | 0 | 1 |
| **vehicle** | 33 | 0 | 467 | 0 |
| **work** | 22 | 5 | 2 | 471 |

## Gates

| Gate | Value | Limit | |
|---|---|---|---|
| float_accuracy_min | 0.9685 | 0.94 | pass |
| int8_accuracy_drop_max | 0.004 | 0.015 | pass |
| c_parity_min | 1.0 | 1.0 | pass |
| flash_bytes_max | 1081 | 2048 | pass |
| ram_bytes_max | 960 | 1024 | pass |
| train_event_recall_min | 1.0 | 0.95 | pass |
| false_alarms_per_hour_max | 0.0 | 6.0 | pass |
