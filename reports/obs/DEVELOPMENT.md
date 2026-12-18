# Observability map: development report (training units only)

Cross-fitted permutation test: every held-out unit is grouped by the rule learned without it; labels permuted among the periods of each unit.

## Controlled experiments: rejection rate at alpha = 0.05

| bank | c | beta | rejected / tests | rate | 90% CP interval |
|---|---|---|---|---|---|
| C-MAPSS | 0.5 | 0 | 0/3 | 0.00 | [0.00, 0.63] |
| C-MAPSS | 0.5 | 1 | 7/8 | 0.88 | [0.53, 0.99] |
| C-MAPSS | 0.5 | 2 | 7/8 | 0.88 | [0.53, 0.99] |
| C-MAPSS | 0.5 | 3 | 8/8 | 1.00 | [0.69, 1.00] |
| C-MAPSS | 2 | 0 | 0/1 | 0.00 | [0.00, 0.95] |
| C-MAPSS | 2 | 1 | 8/8 | 1.00 | [0.69, 1.00] |
| C-MAPSS | 2 | 2 | 8/8 | 1.00 | [0.69, 1.00] |
| C-MAPSS | 2 | 3 | 8/8 | 1.00 | [0.69, 1.00] |
| N-CMAPSS | 0.5 | 0 | 2/18 | 0.11 | [0.02, 0.31] |
| N-CMAPSS | 0.5 | 1 | 18/28 | 0.64 | [0.47, 0.79] |
| N-CMAPSS | 0.5 | 2 | 30/35 | 0.86 | [0.72, 0.94] |
| N-CMAPSS | 0.5 | 3 | 31/35 | 0.89 | [0.76, 0.96] |
| N-CMAPSS | 2 | 0 | 1/11 | 0.09 | [0.00, 0.36] |
| N-CMAPSS | 2 | 1 | 36/36 | 1.00 | [0.92, 1.00] |
| N-CMAPSS | 2 | 2 | 36/36 | 1.00 | [0.92, 1.00] |
| N-CMAPSS | 2 | 3 | 36/36 | 1.00 | [0.92, 1.00] |

## Public benchmarks: cross-fitted test per signal (BH q = 0.05 over all pairs)

| subset | signal | p | explained | BH |
|---|---|---|---|---|
| DS01 | T24 | 0.001 | 0.03 | * |
| DS01 | T30 | 0.001 | 0.19 | * |
| DS01 | T48 | 0.235 | 0.06 |  |
| DS01 | T50 | 0.768 | -0.00 |  |
| DS01 | Ps30 | -- | 0.00 |  |
| DS01 | Nf | -- | 0.00 |  |
| DS01 | Nc | 0.722 | 0.10 |  |
| DS01 | Wf | -- | 0.00 |  |
| DS02 | T24 | 0.001 | 0.08 | * |
| DS02 | T30 | -- | 0.00 |  |
| DS02 | T48 | -- | 0.00 |  |
| DS02 | T50 | 0.267 | 0.02 |  |
| DS02 | Ps30 | -- | 0.00 |  |
| DS02 | Nf | 0.725 | 0.00 |  |
| DS02 | Nc | 0.894 | -0.00 |  |
| DS02 | Wf | -- | 0.00 |  |
| DS03 | T24 | 0.001 | 0.07 | * |
| DS03 | T30 | 0.315 | 0.13 |  |
| DS03 | T48 | 0.162 | 0.00 |  |
| DS03 | T50 | 0.744 | 0.00 |  |
| DS03 | Ps30 | -- | 0.00 |  |
| DS03 | Nf | -- | 0.00 |  |
| DS03 | Nc | 0.925 | 0.00 |  |
| DS03 | Wf | -- | 0.00 |  |
| DS04 | T24 | 0.989 | 0.04 |  |
| DS04 | T30 | 0.002 | 0.00 | * |
| DS04 | T48 | -- | 0.00 |  |
| DS04 | T50 | 0.985 | 0.06 |  |
| DS04 | Ps30 | 0.909 | 0.00 |  |
| DS04 | Nf | -- | 0.00 |  |
| DS04 | Nc | 0.001 | 0.05 | * |
| DS04 | Wf | 0.743 | 0.00 |  |
| DS05 | T24 | 0.001 | 0.22 | * |
| DS05 | T30 | 0.070 | 0.01 |  |
| DS05 | T48 | -- | 0.00 |  |
| DS05 | T50 | -- | 0.00 |  |
| DS05 | Ps30 | -- | 0.00 |  |
| DS05 | Nf | -- | 0.00 |  |
| DS05 | Nc | -- | 0.00 |  |
| DS05 | Wf | 0.273 | 0.00 |  |
| DS06 | T24 | 0.860 | 0.13 |  |
| DS06 | T30 | 0.794 | -0.00 |  |
| DS06 | T48 | 0.006 | 0.01 | * |
| DS06 | T50 | 0.001 | 0.00 | * |
| DS06 | Ps30 | -- | 0.00 |  |
| DS06 | Nf | -- | 0.00 |  |
| DS06 | Nc | -- | 0.00 |  |
| DS06 | Wf | -- | 0.00 |  |
| DS07 | T24 | 0.429 | 0.02 |  |
| DS07 | T30 | -- | 0.00 |  |
| DS07 | T48 | 0.656 | 0.02 |  |
| DS07 | T50 | 0.364 | 0.03 |  |
| DS07 | Ps30 | -- | 0.00 |  |
| DS07 | Nf | 0.794 | -0.00 |  |
| DS07 | Nc | 0.636 | 0.04 |  |
| DS07 | Wf | -- | 0.00 |  |
| DS08a | T24 | 0.581 | 0.00 |  |
| DS08a | T30 | -- | 0.00 |  |
| DS08a | T48 | 0.811 | -0.00 |  |
| DS08a | T50 | 0.878 | -0.00 |  |
| DS08a | Ps30 | -- | 0.00 |  |
| DS08a | Nf | -- | 0.00 |  |
| DS08a | Nc | 0.835 | 0.07 |  |
| DS08a | Wf | -- | 0.00 |  |
| DS08c | T24 | 0.529 | 0.00 |  |
| DS08c | T30 | 0.378 | 0.02 |  |
| DS08c | T48 | 0.701 | 0.33 |  |
| DS08c | T50 | -- | 0.00 |  |
| DS08c | Ps30 | -- | 0.00 |  |
| DS08c | Nf | -- | 0.00 |  |
| DS08c | Nc | 0.777 | 0.00 |  |
| DS08c | Wf | -- | 0.00 |  |
| FD001 | T24 | -- | 0.00 |  |
| FD001 | T30 | -- | 0.00 |  |
| FD001 | T50 | -- | 0.00 |  |
| FD001 | P30 | -- | 0.00 |  |
| FD001 | Ps30 | -- | 0.00 |  |
| FD001 | Nf | -- | 0.00 |  |
| FD001 | Nc | 0.987 | 0.01 |  |
| FD001 | phi | -- | 0.00 |  |
| FD002 | T24 | 0.001 | 0.06 | * |
| FD002 | T30 | 0.088 | 0.00 |  |
| FD002 | T50 | 0.001 | 0.02 | * |
| FD002 | P30 | 0.001 | 0.19 | * |
| FD002 | Ps30 | 0.001 | 0.01 | * |
| FD002 | Nf | 0.118 | 0.02 |  |
| FD002 | Nc | 0.509 | 0.02 |  |
| FD002 | phi | 0.001 | 0.27 | * |
| FD003 | T24 | 0.297 | 0.00 |  |
| FD003 | T30 | -- | 0.00 |  |
| FD003 | T50 | -- | 0.00 |  |
| FD003 | P30 | 0.330 | 0.00 |  |
| FD003 | Ps30 | -- | 0.00 |  |
| FD003 | Nf | 0.168 | 0.00 |  |
| FD003 | Nc | -- | 0.00 |  |
| FD003 | phi | -- | 0.00 |  |
| FD004 | T24 | 0.001 | 0.04 | * |
| FD004 | T30 | 0.055 | 0.02 |  |
| FD004 | T50 | 0.292 | 0.00 |  |
| FD004 | P30 | 0.821 | 0.05 |  |
| FD004 | Ps30 | 0.010 | 0.02 | * |
| FD004 | Nf | 0.375 | 0.00 |  |
| FD004 | Nc | 0.760 | 0.00 |  |
| FD004 | phi | 0.999 | 0.00 |  |

Pairs rejected after BH: 16 of 104

## Rules (all training units)

### DS01
    T24:
      sensitivity +4.23 (66% of periods) if (TRA <= 70.8)
      sensitivity +6.21 (34% of periods) if (TRA > 70.8)
    T30:
      sensitivity -1.63 (30% of periods) if (27.4 < TRA <= 53.3)
      sensitivity -2.76 (70% of periods) if (TRA <= 27.4) or (TRA > 53.3)
    T48: a single group, sensitivity +13.54
    T50: a single group, sensitivity +14.65
    Ps30: a single group, sensitivity -0.42
    Nf: a single group, sensitivity +0.06
    Nc: a single group, sensitivity -7.09
    Wf: a single group, sensitivity +0.86

### DS02
    T24:
      sensitivity +5.52 (67% of periods) if (TRA <= 74.6) or (TRA > 81.8)
      sensitivity +7.17 (33% of periods) if (74.6 < TRA <= 81.8)
    T30: a single group, sensitivity -3.69
    T48: a single group, sensitivity +19.62
    T50:
      sensitivity +19.79 (32% of periods) if (TRA <= 78.9 and T2 <= 484)
      sensitivity +22.35 (68% of periods) if (TRA > 78.9 and T2 <= 484) or (T2 > 484)
    Ps30: a single group, sensitivity -0.65
    Nf: a single group, sensitivity +0.02
    Nc: a single group, sensitivity -8.60
    Wf: a single group, sensitivity +1.23

### DS03
    T24:
      sensitivity +5.10 (69% of periods) if (TRA <= 71)
      sensitivity +7.42 (31% of periods) if (TRA > 71)
    T30: a single group, sensitivity -2.83
    T48:
      sensitivity +13.61 (85% of periods) if (TRA <= 27.8) or (TRA > 41.6)
      sensitivity +12.50 (15% of periods) if (27.8 < TRA <= 41.6)
    T50: a single group, sensitivity +14.06
    Ps30: a single group, sensitivity -0.76
    Nf: a single group, sensitivity -0.03
    Nc: a single group, sensitivity -8.35
    Wf: a single group, sensitivity +0.89

### DS04
    T24:
      sensitivity -1.54 (39% of periods) if (69 < TRA <= 81.1)
      sensitivity -0.43 (61% of periods) if (TRA <= 69) or (TRA > 81.1)
    T30:
      sensitivity -2.01 (68% of periods) if (TRA > 54.4)
      sensitivity +0.29 (32% of periods) if (TRA <= 54.4)
    T48:
      sensitivity -1.42 (77% of periods) if (TRA <= 30.2) or (TRA > 54.4)
      sensitivity +0.20 (23% of periods) if (30.2 < TRA <= 54.4)
    T50:
      sensitivity +0.67 (88% of periods) if (TRA <= 30.3) or (TRA > 45.9)
      sensitivity +1.37 (12% of periods) if (30.3 < TRA <= 45.9)
    Ps30:
      sensitivity -0.69 (72% of periods) if (TRA <= 77.4)
      sensitivity -1.34 (28% of periods) if (TRA > 77.4)
    Nf: a single group, sensitivity -0.04
    Nc:
      sensitivity -2.04 (79% of periods) if (TRA <= 54.4 and T2 > 505) or (TRA > 54.4)
      sensitivity +0.53 (21% of periods) if (TRA <= 54.4 and T2 <= 505)
    Wf: a single group, sensitivity -0.64

### DS05
    T24:
      sensitivity +4.11 (66% of periods) if (TRA <= 69.9)
      sensitivity +7.10 (34% of periods) if (TRA > 69.9)
    T30: a single group, sensitivity +12.76
    T48: a single group, sensitivity +13.63
    T50: a single group, sensitivity +14.82
    Ps30: a single group, sensitivity -0.36
    Nf: a single group, sensitivity -0.12
    Nc: a single group, sensitivity +10.20
    Wf: a single group, sensitivity +0.81

### DS06
    T24: a single group, sensitivity +5.89
    T30: a single group, sensitivity +12.55
    T48:
      sensitivity +11.86 (61% of periods) if (TRA <= 67.3)
      sensitivity +15.19 (39% of periods) if (TRA > 67.3)
    T50: a single group, sensitivity +14.33
    Ps30: a single group, sensitivity -0.32
    Nf: a single group, sensitivity -0.12
    Nc: a single group, sensitivity +12.32
    Wf: a single group, sensitivity +0.79

### DS07
    T24: a single group, sensitivity +3.28
    T30: a single group, sensitivity -1.29
    T48:
      sensitivity +10.09 (13% of periods) if (TRA <= 30.9)
      sensitivity +12.69 (87% of periods) if (TRA > 30.9)
    T50: a single group, sensitivity +14.34
    Ps30: a single group, sensitivity -0.25
    Nf: a single group, sensitivity -0.14
    Nc: a single group, sensitivity -5.70
    Wf: a single group, sensitivity +0.86

### DS08a
    T24:
      sensitivity +1.89 (27% of periods) if (56.8 < TRA <= 70.6) or (TRA > 81.1)
      sensitivity +2.10 (73% of periods) if (TRA <= 56.8) or (70.6 < TRA <= 81.1)
    T30: a single group, sensitivity +5.88
    T48:
      sensitivity +12.32 (36% of periods) if (TRA <= 72.1 and T2 <= 499) or (TRA <= 28.8 and T2 > 499)
      sensitivity +13.87 (64% of periods) if (TRA > 72.1 and T2 <= 499) or (TRA > 28.8 and T2 > 499)
    T50: a single group, sensitivity +15.76
    Ps30: a single group, sensitivity -0.19
    Nf: a single group, sensitivity +0.13
    Nc:
      sensitivity -2.88 (44% of periods) if (26.8 < TRA <= 59.5)
      sensitivity -3.47 (56% of periods) if (TRA <= 26.8) or (TRA > 59.5)
    Wf: a single group, sensitivity +0.58

### DS08c
    T24: a single group, sensitivity +3.66
    T30: a single group, sensitivity +3.94
    T48: a single group, sensitivity +13.78
    T50: a single group, sensitivity +16.02
    Ps30: a single group, sensitivity -0.24
    Nf: a single group, sensitivity -0.01
    Nc: a single group, sensitivity -4.33
    Wf: a single group, sensitivity +0.40

### FD001
    T24: a single group, sensitivity +2.71
    T30: a single group, sensitivity +2.82
    T50: a single group, sensitivity +3.22
    P30: a single group, sensitivity -2.69
    Ps30: a single group, sensitivity +3.26
    Nf: a single group, sensitivity +2.12
    Nc: a single group, sensitivity +4.32
    phi: a single group, sensitivity -2.86

### FD002
    T24:
      sensitivity +1.62 (15% of periods) if (op3 <= 80)
      sensitivity +2.84 (85% of periods) if (op3 > 80)
    T30: a single group, sensitivity +2.61
    T50:
      sensitivity +3.22 (50% of periods) if (op1 <= 38.5 and op2 > 0.251)
      sensitivity +3.76 (50% of periods) if (op2 <= 0.251) or (op1 > 38.5 and op2 > 0.251)
    P30:
      sensitivity -1.12 (46% of periods) if (op1 > 20 and op2 <= 0.841)
      sensitivity -2.84 (54% of periods) if (op1 <= 20) or (op1 > 20 and op2 > 0.841)
    Ps30:
      sensitivity +4.02 (88% of periods) if (op2 > 0.00145)
      sensitivity +4.89 (12% of periods) if (op2 <= 0.00145)
    Nf: a single group, sensitivity +1.35
    Nc: a single group, sensitivity +2.83
    phi:
      sensitivity -1.35 (65% of periods) if (op1 > 20)
      sensitivity -3.61 (35% of periods) if (op1 <= 20)

### FD003
    T24: a single group, sensitivity +2.66
    T30: a single group, sensitivity +3.01
    T50: a single group, sensitivity +3.48
    P30: a single group, sensitivity +2.93
    Ps30: a single group, sensitivity +3.69
    Nf: a single group, sensitivity +1.88
    Nc: a single group, sensitivity +4.40
    phi: a single group, sensitivity +3.10

### FD004
    T24:
      sensitivity +1.93 (60% of periods) if (op1 <= 22.5 and op2 > 0.701) or (op1 > 22.5)
      sensitivity +2.53 (40% of periods) if (op1 <= 22.5 and op2 <= 0.701)
    T30:
      sensitivity +2.13 (33% of periods) if (20 < op1 <= 42)
      sensitivity +2.71 (67% of periods) if (op1 <= 20) or (op1 > 42)
    T50: a single group, sensitivity +3.00
    P30: a single group, sensitivity +1.75
    Ps30:
      sensitivity +3.15 (33% of periods) if (op1 <= 0.00205) or (10 < op1 <= 25)
      sensitivity +3.44 (67% of periods) if (0.00205 < op1 <= 10) or (op1 > 25)
    Nf: a single group, sensitivity +2.04
    Nc:
      sensitivity +3.52 (22% of periods) if (op3 <= 80) or (op1 > 42 and op3 > 80)
      sensitivity +4.95 (78% of periods) if (op1 <= 42 and op3 > 80)
    phi:
      sensitivity +1.30 (55% of periods) if (op1 > 22.5)
      sensitivity +2.80 (45% of periods) if (op1 <= 22.5)

## Prognosis, nested CV (post-onset MAE, unweighted mean over subsets)

- C-MAPSS FD002+FD004: gbm 13.19, gbm_obs 12.92, mlp 13.42, mlp_obs 13.06
- C-MAPSS FD001+FD003: gbm 11.70, gbm_obs 11.82, mlp 12.08, mlp_obs 12.27
- N-CMAPSS: gbm 5.80, gbm_obs 5.79, mlp 8.14, mlp_obs 8.09
