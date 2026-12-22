## PICR pretraining variants (excite.npz; val = held-out ID windows; OOD = excite_ood 2–4.5 kg). Per-seed OOD values are listed s0 / s1 / s2.

| variant | seeds | val 8-step err [cm] | m̂_H Spearman ID | m̂_H MAE ID [kg] | m̂_H slope OOD (per seed) | m̂_H Spearman OOD (per seed) | m̂_H MAE OOD [kg] | m̂_g slope OOD (per seed) |
|---|---|---|---|---|---|---|---|---|
| default: FiLM limit 1.0, T 1.0, InfoNCE 0.1 | 3 | 1.200 ± 0.095 | 0.997 | 0.018 | -0.58 / +0.72 / +0.29 | -0.85 / +0.77 / +0.17 | 1.45 | -0.56 / +0.94 / +0.34 |
| FiLM limit 0.3, T 3.0 (Franka paper gate) | 3 | 1.175 ± 0.042 | 0.997 | 0.019 | +0.75 / -0.76 / -0.82 | +0.85 / -0.93 / -0.93 | 2.36 | +0.38 / -0.74 / -0.86 |
| FiLM limit 1.0, T 3.0 | 3 | 1.149 ± 0.072 | 0.997 | 0.019 | +4.73 / -0.17 / +0.62 | +0.89 / -0.33 / +0.88 | 2.35 | +1.27 / +0.22 / +0.47 |
| InfoNCE off (rollout + KL only) | 3 | 0.815 ± 0.047 | 0.999 | 0.008 | +1.04 / +0.98 / +1.00 | +0.95 / +0.96 / +0.95 | 0.17 | +0.95 / +0.95 / +0.92 |

**Selection (pre-registered rule):** best mean ID error = `InfoNCE off (rollout + KL only)` (0.815 cm) vs default 1.200 cm → **InfoNCE off (rollout + KL only) selected**.