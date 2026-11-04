# F3 ablation, val graded table (2026-11-04)

Setup (D-029, D-030, D-031). All arms trained on shards_b012 with the D-025 labels. Every arm is graded on the same 502
f3ii val prompts. Arm (i)'s own val build (435 records) is not used. View a = `sft/legacy25/sft.val.jsonl`, view b =
`sft/f3ii/sft.val.jsonl` (complete targets, excluded relations carried as declared). Grading is as declared (iron rule
1). The E0 adapter row is a reference only, not the control. Script `scripts/ablation_grade.py`, paired bootstrap per
record (`--compare`), intervals are 95 %.

## 1. Per-arm numbers, view b (view a P / R in the last column)

| arm | P | R | schema reject | bare share | gather full recall | carried recall | view a P / R |
|---|---|---|---|---|---|---|---|
| control legacy25 seed 0 | 0.903 | 0.888 | 12.5 % | 1.98 % | 0.466 | 0.105 | 0.901 / 0.900 |
| control legacy25 seed 1 | 0.896 | 0.880 | 13.1 % | 1.99 % | 0.435 | 0.141 | 0.894 / 0.892 |
| f3i exclude_garment | 0.873 | 0.867 | 2.0 % | 0.14 % | 0.358 | 0.236 | 0.869 / 0.877 |
| f3ii carry_declared | 0.891 | 0.891 | 0.2 % | 0.02 % | 0.451 | 0.551 | 0.882 / 0.896 |
| E0 adapter (reference) | 0.900 | 0.870 | 28.1 % | 3.5 % | 0.404 | n/a | n/a |

Carried recall is over the 276 relations that the D-030 exclusion would drop and f3ii carries as declared.

## 2. Paired differences, view b, in percentage points [95 % interval]

| comparison | P | R | schema reject | bare share | gather recall |
|---|---|---|---|---|---|
| seed 1 − seed 0 (noise floor) | −0.67 [−1.47, +0.10] | −0.79 [−1.58, −0.06] | +0.60 [−1.20, +2.39] | +0.01 [−0.28, +0.28] | −3.02 [−7.94, +1.51] |
| f3ii − seed 0 | −1.24 [−2.07, −0.41] | +0.25 [−0.60, +1.09] | −12.35 [−15.34, −9.56] | −1.96 [−2.48, −1.52] | −1.45 [−7.17, +4.26] |
| f3ii − seed 1 | −0.57 [−1.40, +0.27] | +1.04 [+0.18, +1.87] | −12.95 [−15.94, −10.16] | −1.97 [−2.49, −1.51] | +1.57 [−3.79, +7.20] |
| f3i − seed 0 | −3.05 [−4.04, −2.09] | −2.09 [−3.05, −1.21] | −10.56 [−13.55, −7.77] | −1.84 [−2.36, −1.38] | −10.76 [−16.21, −5.40] |
| f3i − seed 1 | −2.38 [−3.26, −1.55] | −1.30 [−2.15, −0.51] | −11.16 [−13.94, −8.17] | −1.86 [−2.37, −1.38] | −7.74 [−12.46, −2.84] |
| f3ii − f3i | +1.80 [+1.01, +2.65] | +2.34 [+1.48, +3.18] | −1.79 [−3.19, −0.80] | −0.11 [−0.23, −0.01] | +9.31 [+4.20, +14.43] |

View a against seed 0: f3ii P −1.93 [−2.80, −1.08], R −0.45 [−1.24, +0.33].

View b grades f3ii on its own target definition (the excluded relations carried as declared), so it favours the arm
whose targets it was built from. View a, the legacy targets without the carried relations, is the conservative view
for f3ii: there its carried predictions count as false positives.

## 2b. Per-type recall, all six types (D-030 per-type floor 2 pp)

Per arm:

| arm | view | seam_equal | ease | gather | mirror | dimension | dart |
|---|---|---|---|---|---|---|---|
| seed 0 | a | 0.987 | 0.619 | 0.495 | 0.998 | 0.970 | 1.000 |
| seed 1 | a | 0.981 | 0.613 | 0.458 | 0.998 | 0.966 | 1.000 |
| f3i | a | 0.981 | 0.597 | 0.375 | 0.994 | 0.946 | 0.993 |
| f3ii | a | 0.985 | 0.597 | 0.460 | 0.998 | 0.988 | 1.000 |
| seed 0 | b | 0.979 | 0.612 | 0.466 | 0.998 | 0.970 | 1.000 |
| seed 1 | b | 0.974 | 0.607 | 0.435 | 0.998 | 0.966 | 1.000 |
| f3i | b | 0.976 | 0.589 | 0.358 | 0.994 | 0.946 | 0.993 |
| f3ii | b | 0.985 | 0.589 | 0.451 | 0.998 | 0.988 | 1.000 |

Paired differences in pp [95 % interval], view a:

| comparison | seam_equal | ease | gather | mirror | dimension | dart |
|---|---|---|---|---|---|---|
| seed 1 − seed 0 | −0.53 [−1.14, +0.00] | −0.53 [−2.71, +1.76] | −3.61 [−8.86, +1.31] | −0.08 [−0.25, +0.00] | −0.40 [−2.24, +1.33] | 0 |
| f3ii − seed 0 | −0.19 [−0.59, +0.17] | −2.22 [−5.15, +0.77] | −3.42 [−9.30, +2.27] | 0 | +1.84 [+0.28, +3.53] | 0 |
| f3ii − seed 1 | +0.34 [−0.21, +0.94] | −1.68 [−3.91, +0.47] | +0.18 [−5.70, +6.09] | +0.08 [+0.00, +0.25] | +2.24 [+0.36, +4.14] | 0 |
| f3i − seed 0 | −0.59 [−1.19, −0.06] | −2.22 [−5.69, +1.42] | −11.96 [−17.99, −6.23] | −0.47 [−1.01, +0.00] | −2.37 [−4.34, −0.58] | −0.71 [−2.29, +0.00] |
| f3i − seed 1 | −0.06 [−0.55, +0.47] | −1.68 [−4.91, +1.50] | −8.36 [−13.40, −3.26] | −0.39 [−0.96, +0.08] | −1.97 [−4.15, +0.00] | −0.71 [−2.29, +0.00] |
| f3ii − f3i | +0.40 [−0.07, +0.91] | +0.00 [−3.00, +3.22] | +8.54 [+3.25, +13.86] | +0.47 [+0.00, +1.01] | +4.21 [+2.24, +6.39] | +0.71 [+0.00, +2.29] |

Paired differences in pp [95 % interval], view b:

| comparison | seam_equal | ease | gather | mirror | dimension | dart |
|---|---|---|---|---|---|---|
| seed 1 − seed 0 | −0.51 [−1.11, +0.02] | −0.52 [−2.67, +1.73] | −3.02 [−7.94, +1.51] | −0.08 [−0.25, +0.00] | −0.40 [−2.24, +1.33] | 0 |
| f3ii − seed 0 | +0.60 [+0.08, +1.10] | −2.36 [−5.25, +0.67] | −1.45 [−7.17, +4.26] | 0 | +1.84 [+0.28, +3.53] | 0 |
| f3ii − seed 1 | +1.10 [+0.49, +1.77] | −1.84 [−4.14, +0.36] | +1.57 [−3.79, +7.20] | +0.08 [+0.00, +0.25] | +2.24 [+0.36, +4.14] | 0 |
| f3i − seed 0 | −0.31 [−0.92, +0.26] | −2.36 [−5.86, +1.22] | −10.76 [−16.21, −5.40] | −0.47 [−1.01, +0.00] | −2.37 [−4.34, −0.58] | −0.71 [−2.29, +0.00] |
| f3i − seed 1 | +0.20 [−0.33, +0.77] | −1.84 [−5.08, +1.30] | −7.74 [−12.46, −2.84] | −0.39 [−0.96, +0.08] | −1.97 [−4.15, +0.00] | −0.71 [−2.29, +0.00] |
| f3ii − f3i | +0.91 [+0.38, +1.51] | +0.00 [−2.96, +3.19] | +9.31 [+4.20, +14.43] | +0.47 [+0.00, +1.01] | +4.21 [+2.24, +6.39] | +0.71 [+0.00, +2.29] |

## 2c. Diagnostics added after D-034 (grader 124094e, `grade_v2.json` per arm)

Ease and the other seam types split by provenance, view b (recall, n). Original = also in view a; carried = only in
view b (the relations D-030 would exclude).

| arm | seam_equal orig | ease orig | gather orig | seam_equal carried | ease carried | gather carried |
|---|---|---|---|---|---|---|
| seed 0 | 0.987 (10,586) | 0.619 (1,128) | 0.495 (2,190) | 0.152 (99) | 0.133 (15) | 0.074 (162) |
| seed 1 | 0.981 | 0.614 | 0.458 | 0.172 | 0.133 | 0.124 |
| f3i | 0.981 | 0.597 | 0.375 | 0.444 | 0.000 | 0.130 |
| f3ii | 0.985 | 0.597 | 0.460 | 1.000 | 0.000 | 0.327 |

The ease drop of f3ii against seed 0 (−2.2 pp) sits in the original relations (0.619 to 0.597 on 1,128), not in the
carried subset, which holds only 15 ease relations (f3ii declares 13 of them gather). The carried subset does not
explain the ease miss; it stays a cost of the arm.

Seam-level all-correct (D-033 (b)), share of program rules whose every GT seam relation is matched as declared:

| arm | view | rules | all | size ≥2 | size 1 | 2 | 3 | 4–9 | ≥10 |
|---|---|---|---|---|---|---|---|---|---|
| seed 0 | a | 9,039 | 0.938 | 0.786 | 0.998 | 0.828 | 0.650 | 0.474 | 0.812 |
| seed 1 | a | 9,039 | 0.933 | 0.767 | 0.998 | 0.813 | 0.600 | 0.434 | 0.818 |
| f3i | a | 9,039 | 0.927 | 0.747 | 0.997 | 0.804 | 0.525 | 0.371 | 0.788 |
| f3ii | a | 9,039 | 0.934 | 0.768 | 0.999 | 0.815 | 0.596 | 0.429 | 0.824 |
| seed 0 | b | 9,145 | 0.929 | 0.756 | 0.998 | 0.802 | 0.602 | 0.440 | 0.792 |
| seed 1 | b | 9,145 | 0.924 | 0.740 | 0.999 | 0.788 | 0.552 | 0.413 | 0.804 |
| f3i | b | 9,145 | 0.919 | 0.723 | 0.999 | 0.781 | 0.506 | 0.348 | 0.780 |
| f3ii | b | 9,145 | 0.930 | 0.758 | 0.999 | 0.804 | 0.610 | 0.408 | 0.815 |

Rules of size ≥2: 2,532 (a) / 2,632 (b). Size ≥2, paired pp: seed 1 − seed 0 −1.86 [−3.30, −0.47] (a), −1.63
[−3.02, −0.27] (b); f3ii − seed 0 −1.78 [−3.24, −0.36] (a), +0.19 [−1.38, +1.80] (b); f3ii − seed 1 +0.08 [−1.45,
+1.66] (a), +1.82 [+0.20, +3.48] (b); f3i − seed 0 −3.87 [−5.56, −2.16] (a), −3.27 [−4.95, −1.63] (b). The paper's
headline pair is "all" and "size ≥2" (D-035).

Rule counts by size, view a / b: 1: 6,507 / 6,513; 2: 1,952 / 2,021; 3: 240 / 259; 4–9: 175 / 184; ≥10: 165 / 168.
Every GT seam relation was mapped to a rule (0 unmapped). Paired differences, all-rules share in pp: seed 1 − seed 0
−0.48 [−0.88, −0.09] (a), −0.42 [−0.82, −0.02] (b); f3ii − seed 0 −0.40 [−0.81, +0.01] (a), +0.13 [−0.32, +0.59]
(b); f3ii − seed 1 +0.08 [−0.34, +0.53] (a), +0.55 [+0.09, +1.02] (b); f3i − seed 0 −1.10 [−1.57, −0.60] (a), −0.91
[−1.38, −0.43] (b). Size buckets 3 and up have wide intervals (240 rules or fewer).

Ratio-shortcut guard baseline for F1 (plan §4), threshold long / short ≤ 1.08 ease, else gather:

| arm | view | ease/gather decisions | agree with threshold | GT ease, ratio > 1.08: recall (n) | GT gather, ratio ≤ 1.08: recall (n) |
|---|---|---|---|---|---|
| seed 0 | a | 3,094 | 0.869 | 0.611 (149) | 0.000 (3) |
| seed 1 | a | 3,087 | 0.843 | 0.624 (149) | 0.000 (3) |
| f3i | a | 3,117 | 0.809 | 0.571 (149) | 0.667 (3) |
| f3ii | a | 3,172 | 0.849 | 0.597 (149) | 0.000 (3) |
| seed 0 | b | 3,185 | 0.865 | 0.571 (161) | 0.000 (50) |
| seed 1 | b | 3,181 | 0.840 | 0.584 (161) | 0.000 (50) |
| f3i | b | 3,284 | 0.804 | 0.528 (161) | 0.060 (50) |
| f3ii | b | 3,349 | 0.840 | 0.553 (161) | 0.320 (50) |

The disagree subset is mostly GT ease with a measured ratio above 1.08 (149 to 161). The gather side is 3 relations in
view a and 50 in view b, almost all carried relations. F1 is judged against the f3ii rows.

## 3. Reading

1. f3ii is the F3 winner. Against both control seeds it removes almost all schema rejections (12.5–13.1 % to 0.2 %)
   and bare stitches (about 2 % to 0.02 %), and recalls 55 % of the carried relations against 11–14 %.
2. Recall is level with the controls: the seed 0 interval contains 0, and against seed 1 it is higher.
3. Precision in view b is 0.57–1.24 pp below the controls. That is the same order as the seed 1 − seed 0 gap (0.67 pp),
   and against seed 1 the interval contains 0. It is reported as a small cost, not hidden. In view a the gap is larger
   (1.93 pp vs seed 0) because view a lacks the carried relations, so predicting them counts against precision there.
   Criterion miss (D-034): against the control (seed 0, view b) f3ii's precision is −1.24 pp, which misses the D-030
   1 pp floor by 0.24 pp. Against seed 1 it passes (−0.57 pp). The schema-rejection criterion (10 pp) passes on the
   point estimate (−12.35 pp), and the interval's near end is 9.56 pp.
4. Per type (§2b): seam_equal, mirror and dart are level, and dimension is higher (+1.8 to +2.2 pp, intervals exclude
   0). Ease is −2.36 pp (view b) and −2.22 pp (view a) against seed 0, which misses the 2 pp floor on the point estimate
   with intervals that contain 0. Against seed 1 it is −1.84 / −1.68 pp and passes. Gather is −1.45 pp (view b) and
   −3.42 pp (view a) against seed 0, so view a also misses the floor on the point estimate. That is within the
   seed 1 − seed 0 gather gap (−3.02 / −3.61 pp), and against seed 1 gather is level. These two per-type misses go into
   the report as costs beside the precision miss.
5. f3i loses to f3ii on every stitch metric except ease (level), and to both controls on P, R and gather recall, beyond the seed floor.
6. f3ii's bare share is 0.02 %, under the 0.5 % trigger, so §3(a) forced completion is not needed.

Status: val only, shards_b012, pilot scale. The paper's numbers come from the freeze build on shards_full (D-032).
