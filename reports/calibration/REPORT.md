# Null simulation of the external permutation test

The two-stage rules of seed 0 are fixed and the test units keep their order of periods. Every signal is replaced by 0.5 * D plus noise, with the same slope in both groups, so every rejection is false. 500 simulated test fleets per scenario, 28 testable pairs out of 104, 999 free within-unit permutations per pair (reused in all replicates).

- independent: standard normal noise.
- flight: residuals detrended within every unit and stratum (as in R1), multiplied by a stationary Gaussian AR(1) factor (lag-one correlation 0.6 across cycles) common to the periods and signals of a cycle.

## All pairs

| noise | rejected at alpha, among tests | rejected at alpha, over all pairs | replicates with some BH rejection | 95% Wilson interval |
|---|---|---|---|---|
| independent | 4.91% | 1.32% | 19/500 (3.80%) | 2.45% - 5.86% |
| flight | 11.54% | 3.11% | 145/500 (29.00%) | 25.19% - 33.13% |

Under the global null the false discovery rate of BH equals the probability of at least one rejection. The Wilson interval reflects simulation error only.

## By benchmark

BH is applied to the joint family of all testable pairs, as in the study.

| noise | benchmark | pairs | rejected at alpha, among tests | range over pairs | replicates with some BH rejection in the benchmark |
|---|---|---|---|---|---|
| independent | C-MAPSS | 10 | 4.74% | 3.8% - 5.4% | 5/500 (1.0%) |
| independent | N-CMAPSS | 18 | 5.01% | 3.6% - 7.8% | 15/500 (3.0%) |
| flight | C-MAPSS | 10 | 5.26% | 4.2% - 6.4% | 18/500 (3.6%) |
| flight | N-CMAPSS | 18 | 15.02% | 4.6% - 27.8% | 140/500 (28.0%) |

## Observed p-values against the simulated null

For every testable pair: the external p-value of the study (seed 0), whether it passed BH, and the number of simulated null replicates with a p-value at most as large.

| subset | signal | observed p | BH | independent | flight | rejected at alpha: independent | rejected at alpha: flight |
|---|---|---|---|---|---|---|---|
| DS01 | T24 | 0.001 | * | 1 | 15 | 0.052 | 0.218 |
| DS01 | T30 | 0.002 | * | 1 | 23 | 0.068 | 0.254 |
| DS02 | T24 | 0.042 |  | 14 | 131 | 0.040 | 0.278 |
| DS02 | T50 | 0.041 |  | 14 | 42 | 0.040 | 0.104 |
| DS03 | T24 | 0.833 |  | 408 | 434 | 0.052 | 0.180 |
| DS03 | T48 | 0.001 | * | 0 | 4 | 0.078 | 0.160 |
| DS04 | T24 | 0.009 | * | 3 | 28 | 0.044 | 0.158 |
| DS04 | T30 | 0.002 | * | 1 | 8 | 0.040 | 0.110 |
| DS04 | T48 | 0.153 |  | 67 | 126 | 0.042 | 0.126 |
| DS04 | T50 | 0.582 |  | 294 | 356 | 0.060 | 0.166 |
| DS04 | Ps30 | 0.022 | * | 13 | 12 | 0.050 | 0.062 |
| DS04 | Nc | 0.074 |  | 41 | 30 | 0.056 | 0.046 |
| DS05 | T24 | 0.002 | * | 2 | 19 | 0.036 | 0.230 |
| DS06 | T48 | 0.204 |  | 109 | 154 | 0.058 | 0.120 |
| DS07 | T48 | 0.001 | * | 2 | 1 | 0.042 | 0.068 |
| DS08a | T24 | 0.022 | * | 9 | 75 | 0.040 | 0.220 |
| DS08a | T48 | 0.045 |  | 17 | 63 | 0.038 | 0.132 |
| DS08a | Nc | 0.054 |  | 34 | 36 | 0.066 | 0.072 |
| FD002 | T24 | 0.001 | * | 0 | 1 | 0.046 | 0.052 |
| FD002 | T50 | 0.001 | * | 0 | 2 | 0.050 | 0.050 |
| FD002 | P30 | 0.001 | * | 0 | 2 | 0.048 | 0.064 |
| FD002 | Ps30 | 0.001 | * | 2 | 3 | 0.048 | 0.054 |
| FD002 | phi | 0.001 | * | 0 | 0 | 0.048 | 0.048 |
| FD004 | T24 | 0.001 | * | 0 | 1 | 0.048 | 0.042 |
| FD004 | T30 | 0.001 | * | 0 | 0 | 0.054 | 0.046 |
| FD004 | Ps30 | 0.419 |  | 191 | 214 | 0.040 | 0.060 |
| FD004 | Nc | 0.001 | * | 1 | 1 | 0.054 | 0.062 |
| FD004 | phi | 0.001 | * | 2 | 0 | 0.038 | 0.048 |

This diagnostic is conditional on the fixed rules, the test histories and the two noise models. It does not recalibrate the p-values of the study, refit the screen in every replicate or establish control of the false discovery rate in general.
