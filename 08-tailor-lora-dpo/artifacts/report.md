# Tailor report

## Task adapters (LoRA rank 8, 900 steps each)

| Task | Base exact match | With adapter |
|---|---|---|
| upper | 0% | 100% |
| reverse | 0% | 100% |
| drop | 0% | 100% |

## LoRA vs full fine-tuning on `reverse`

| Run | Trainable params | Optimizer state | Exact match | Shakespeare val loss | Seconds |
|---|---|---|---|---|---|
| base (no tuning) | 0 | 0 | 0% | 1.663 | 0 |
| lora_reverse_r1 | 8,192 (1.01%) | 0.07 MB | 46% | 5.114 | 207 |
| lora_reverse_r2 | 16,384 (2.02%) | 0.13 MB | 88% | 5.551 | 222 |
| lora_reverse_r8 | 65,536 (8.07%) | 0.52 MB | 100% | 6.576 | 186 |
| lora_reverse_r32 | 262,144 (32.27%) | 2.10 MB | 100% | 8.228 | 225 |
| lora_reverse_r32_rs | 262,144 (32.27%) | 2.10 MB | 92% | 9.090 | 214 |
| qlora_reverse_r8 | 65,536 (8.07%) | 0.52 MB | 100% | 6.729 | 200 |
| full_reverse | 812,288 (100.00%) | 6.51 MB | 100% | 7.990 | 197 |

int8 base: 0.91 MB vs 3.25 MB fp32 (28%); val loss 1.664 vs 1.663.

## Serving many adapters on one base

- 64 mixed requests across 3 adapters plus plain base requests
- outputs identical to merged weights: 100%
- one pooled pass 0.27 s vs one merged copy per adapter 0.23 s (0.86x)
- memory: 4.30 MB pooled vs 16.25 MB merged copies (26%)
- merging one adapter into the weights takes 1.3 ms

## DPO alignment (reward: warm words minus dark words per 64 characters)

| Policy | Mean reward | Share positive | Real-word rate | Shakespeare val loss |
|---|---|---|---|---|
| base | 0.08 | 16% | 0.71 | 1.663 |
| DPO beta=0.5 | 0.31 | 26% | 0.68 | 1.687 |
| DPO beta=0.2 | 0.41 | 36% | 0.66 | 1.743 |
| DPO beta=0.1 | 0.85 | 60% | 0.55 | 2.008 |
| base, best of 6 samples | 0.64 | | 0.71 | |

Sample after DPO:

```
You, my lord Fliol meurder was them true wif
As smeeth' bro't go
```
