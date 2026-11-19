# Real-data evidence and timing analysis

S1: 194 selected garments; 170 accepted. Personal subset, not frozen evaluation split.

## S1 validity and failures
Accepted SPR: 133/170; all-output SPR: 152/194.
Originally T2-failing garments: 89; after projection T2 passes: 88. This includes rejected outputs and does not override acceptance.
Accepted T1 failure checks (garment counts; overlap possible): {'spike': 32, 'degenerate_edge': 6}.
Mirror setup elimination counts: {'True': 650}.
Neighbourhood ring/accepted group counts: {(0, True): 200, (0, False): 24, (1, False): 19, (2, False): 17, (3, True): 14, (1, True): 5, (2, True): 2, (3, False): 3, (4, False): 1, (5, True): 1, (4, True): 2}. These count recorded group attempts.
Recorded stalled log events: 0.
all n_free: median=112, p95=244.7, max=338.
all n_rows: median=37, p95=74, max=96.
all runtime_s: median=0.0342507, p95=0.424797, max=9.15965.
all move_max_mm: median=0.923086, p95=19.7211, max=60.8862.
all after_soft_max_mm: median=3.86499e-05, p95=0.000140042, max=0.738278.
all iterations: median=3, p95=100, max=1300.
all soft residual >0.1mm with hard constraints met: 1/194 (residual indicator, not proof of causal conflict).
accepted n_free: median=109, p95=248.2, max=338.
accepted n_rows: median=35, p95=71.1, max=96.
accepted runtime_s: median=0.0289066, p95=0.112055, max=0.483868.
accepted move_max_mm: median=0.768454, p95=1.86339, max=4.62164.
accepted after_soft_max_mm: median=3.09766e-05, p95=0.000120167, max=0.0602507.
accepted iterations: median=2, p95=23.55, max=100.
accepted soft residual >0.1mm with hard constraints met: 0/170 (residual indicator, not proof of causal conflict).
Per-case failures, with garment family, are in projection_failures.csv.
No instrumented row/Jacobian/linear-solve/write-back time split; no max_step sweep or generator-output diagnosis. Single recorded timings cannot establish causal scaling or a universal one-second bound. Mirror elimination is not a separate vertex-map ablation.

## R1: synthetic and personal real subset side by side
The real reference is S1-projected geometry; synthetic references are generated feasible templates. Different populations: comparisons are descriptive, not a paired test of domain effects. Five S1 accepted exports were excluded from repair; exact stitch counts and residuals are in repair_exclusions.csv.
| dataset | method | n | accepted | hard_ok | median recovery | median untouched moved fraction | median runtime ms |
|---|---|---|---|---|---|---|---|
| synthetic | B0 | 2100 | 0 | 11 | 0.0000 | 0.0000 | 0.000 |
| synthetic | B1 | 2100 | 1659 | 2100 | 0.4930 | 0.4828 | 6.605 |
| synthetic | B2 | 2100 | 1963 | 2100 | 0.2689 | 0.6897 | 13.591 |
| synthetic | GN_global | 2100 | 1963 | 2100 | 0.2691 | 0.6897 | 5.097 |
| synthetic | GN_local | 2100 | 1963 | 2100 | 0.2903 | 0.3636 | 5.619 |
| real | B0 | 1980 | 0 | 34 | 0.0000 | 0.0000 | 0.000 |
| real | B1 | 1980 | 1149 | 1938 | 0.5000 | 0.0864 | 43.986 |
| real | B2 | 1980 | 1534 | 1951 | 0.5000 | 0.2069 | 83.041 |
| real | GN_global | 1980 | 1497 | 1947 | 0.5000 | 0.2075 | 25.423 |
| real | GN_local | 1980 | 1501 | 1949 | 0.5000 | 0.1350 | 26.493 |

Wrong-declaration outcomes are in wrong_outcomes.csv. Displacement-budget rejection is not semantic recognition of a wrong declaration. Accepted_undetected cases remain failures of declaration detection.

## A1 real compiler
# A1 C1 stored-pattern compiler extension

Non-quarantined stored patterns: 194; execution errors: 0.
| metric | pass / selected |
|---|---|
| T0_pass | 194/194 |
| T1_pass | 139/194 |
| T2_pass | 105/194 |
| T2g_pass | 194/194 |
| T3_pass | 113/194 |
| audit_pass | 194/194 |
| chord_ok | 165/194 |
| spacing_ok | 95/194 |
| profile_ok | 194/194 |

Failures by check (overlap possible): {'T1_pass': 55, 'T2_pass': 89, 'T3_pass': 81, 'chord_ok': 29, 'spacing_ok': 99}. Independent DXF round-trip success does not imply notch/spacing/chord success.

## Figure
runtime_scaling: A shows one recorded solve per real garment, log runtime axis, no omitted failures. B shows medians with min–max bars over five timing repeats per size/method; repeats are not independent garments. Disconnected topology only. Serifs use installed DejaVu Serif.
