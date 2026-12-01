# Walking comparison on the goal test sets

Same episodes for all policies. Made by `scripts/walking_compare.py` from `validation/episodes/`. Rough-L10-C1 is the final PPO policy; Student-D1 is distilled from the privileged teacher Teacher-T1 and sees the same 45 inputs as Rough-L10-C1; Teacher-T1 is told the fault, load, velocity and ground and cannot be deployed (shown as the upper reference); Rough-L10 is the earlier candidate; Conventional is the model-based trot baseline.

### goal
| Robot | Method | Episodes | Arrived | Fell walking | Fell lying |
|---|---|---|---|---|---|
| healthy | Rough-L10-C1 | 144 | 1.00 | 0.00 | 0.00 |
| healthy | Student-D1 | 144 | 0.99 | 0.00 | 0.12 |
| healthy | Teacher-T1 | 144 | 0.99 | 0.00 | 0.06 |
| healthy | Rough-L10 | 144 | 1.00 | 0.00 | 0.00 |
| healthy | Conventional | 144 | 0.88 | 0.03 | 0.33 |
| dead motor | Rough-L10-C1 | 864 | 0.85 | 0.10 | 0.09 |
| dead motor | Student-D1 | 864 | 0.86 | 0.08 | 0.34 |
| dead motor | Teacher-T1 | 864 | 0.94 | 0.03 | 0.28 |
| dead motor | Rough-L10 | 864 | 0.86 | 0.09 | 0.01 |
| dead motor | Conventional | 864 | 0.09 | 0.59 | 0.26 |
| dead hip | Rough-L10-C1 | 288 | 0.83 | 0.08 | 0.08 |
| dead hip | Student-D1 | 288 | 0.79 | 0.17 | 0.40 |
| dead hip | Teacher-T1 | 288 | 0.91 | 0.08 | 0.28 |
| dead hip | Rough-L10 | 288 | 0.82 | 0.06 | 0.02 |
| dead hip | Conventional | 288 | 0.06 | 0.64 | 0.19 |
| dead thigh | Rough-L10-C1 | 288 | 0.75 | 0.22 | 0.06 |
| dead thigh | Student-D1 | 288 | 0.92 | 0.02 | 0.23 |
| dead thigh | Teacher-T1 | 288 | 0.98 | 0.00 | 0.14 |
| dead thigh | Rough-L10 | 288 | 0.81 | 0.18 | 0.00 |
| dead thigh | Conventional | 288 | 0.11 | 0.68 | 0.20 |
| dead calf | Rough-L10-C1 | 288 | 0.98 | 0.00 | 0.14 |
| dead calf | Student-D1 | 288 | 0.87 | 0.06 | 0.40 |
| dead calf | Teacher-T1 | 288 | 0.93 | 0.02 | 0.41 |
| dead calf | Rough-L10 | 288 | 0.94 | 0.03 | 0.01 |
| dead calf | Conventional | 288 | 0.08 | 0.45 | 0.40 |

### goal_rough_seed1
| Robot | Method | Episodes | Arrived | Fell walking | Fell lying |
|---|---|---|---|---|---|
| healthy | Rough-L10-C1 | 180 | 0.94 | 0.03 | 0.01 |
| healthy | Student-D1 | 180 | 0.96 | 0.01 | 0.17 |
| healthy | Teacher-T1 | 180 | 0.96 | 0.02 | 0.10 |
| healthy | Rough-L10 | 180 | 0.91 | 0.07 | 0.00 |
| healthy | Conventional | 180 | 0.09 | 0.46 | 0.26 |
| dead motor | Rough-L10-C1 | 2160 | 0.36 | 0.26 | 0.12 |
| dead motor | Student-D1 | 2160 | 0.57 | 0.28 | 0.29 |
| dead motor | Teacher-T1 | 2160 | 0.67 | 0.20 | 0.28 |
| dead motor | Rough-L10 | 2160 | 0.40 | 0.40 | 0.03 |
| dead motor | Conventional | 2160 | 0.01 | 0.61 | 0.24 |
| dead hip | Rough-L10-C1 | 720 | 0.32 | 0.21 | 0.15 |
| dead hip | Student-D1 | 720 | 0.43 | 0.42 | 0.26 |
| dead hip | Teacher-T1 | 720 | 0.56 | 0.33 | 0.27 |
| dead hip | Rough-L10 | 720 | 0.33 | 0.33 | 0.07 |
| dead hip | Conventional | 720 | 0.00 | 0.68 | 0.20 |
| dead thigh | Rough-L10-C1 | 720 | 0.43 | 0.36 | 0.07 |
| dead thigh | Student-D1 | 720 | 0.78 | 0.10 | 0.30 |
| dead thigh | Teacher-T1 | 720 | 0.86 | 0.06 | 0.23 |
| dead thigh | Rough-L10 | 720 | 0.42 | 0.46 | 0.02 |
| dead thigh | Conventional | 720 | 0.01 | 0.68 | 0.14 |
| dead calf | Rough-L10-C1 | 720 | 0.35 | 0.22 | 0.15 |
| dead calf | Student-D1 | 720 | 0.48 | 0.32 | 0.31 |
| dead calf | Teacher-T1 | 720 | 0.60 | 0.20 | 0.33 |
| dead calf | Rough-L10 | 720 | 0.46 | 0.41 | 0.01 |
| dead calf | Conventional | 720 | 0.01 | 0.48 | 0.38 |

### goal_stress
| Robot | Method | Episodes | Arrived | Fell walking | Fell lying |
|---|---|---|---|---|---|
| healthy | Rough-L10-C1 | 96 | 1.00 | 0.00 | 0.00 |
| healthy | Student-D1 | 96 | 1.00 | 0.00 | 0.57 |
| healthy | Teacher-T1 | 96 | 1.00 | 0.00 | 0.36 |
| healthy | Rough-L10 | 96 | 1.00 | 0.00 | 0.00 |
| healthy | Conventional | 96 | 0.65 | 0.06 | 0.41 |
| dead motor | Rough-L10-C1 | 576 | 0.80 | 0.15 | 0.10 |
| dead motor | Student-D1 | 576 | 0.77 | 0.15 | 0.55 |
| dead motor | Teacher-T1 | 576 | 0.88 | 0.07 | 0.58 |
| dead motor | Rough-L10 | 576 | 0.59 | 0.34 | 0.00 |
| dead motor | Conventional | 576 | 0.03 | 0.55 | 0.17 |
| dead hip | Rough-L10-C1 | 192 | 0.82 | 0.09 | 0.08 |
| dead hip | Student-D1 | 192 | 0.60 | 0.34 | 0.43 |
| dead hip | Teacher-T1 | 192 | 0.79 | 0.18 | 0.54 |
| dead hip | Rough-L10 | 192 | 0.48 | 0.43 | 0.01 |
| dead hip | Conventional | 192 | 0.03 | 0.60 | 0.14 |
| dead thigh | Rough-L10-C1 | 192 | 0.61 | 0.34 | 0.07 |
| dead thigh | Student-D1 | 192 | 0.92 | 0.04 | 0.51 |
| dead thigh | Teacher-T1 | 192 | 0.98 | 0.00 | 0.51 |
| dead thigh | Rough-L10 | 192 | 0.46 | 0.48 | 0.00 |
| dead thigh | Conventional | 192 | 0.01 | 0.63 | 0.09 |
| dead calf | Rough-L10-C1 | 192 | 0.97 | 0.01 | 0.15 |
| dead calf | Student-D1 | 192 | 0.78 | 0.08 | 0.72 |
| dead calf | Teacher-T1 | 192 | 0.88 | 0.04 | 0.68 |
| dead calf | Rough-L10 | 192 | 0.84 | 0.11 | 0.00 |
| dead calf | Conventional | 192 | 0.07 | 0.42 | 0.29 |

