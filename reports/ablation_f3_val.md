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

## 3. Reading

1. f3ii is the F3 winner. Against both control seeds it removes almost all schema rejections (12.5–13.1 % to 0.2 %)
   and bare stitches (about 2 % to 0.02 %), and recalls 55 % of the carried relations against 11–14 %.
2. Recall is level with the controls: the seed 0 interval contains 0, and against seed 1 it is higher.
3. Precision in view b is 0.57–1.24 pp below the controls. That is the same order as the seed 1 − seed 0 gap (0.67 pp),
   and against seed 1 the interval contains 0. It is reported as a small cost, not hidden. In view a the gap is larger
   (1.93 pp vs seed 0) because view a lacks the carried relations, so predicting them counts against precision there.
4. f3i loses to f3ii on every stitch metric, and to both controls on P, R and gather recall, beyond the seed floor.
5. f3ii's bare share is 0.02 %, under the 0.5 % trigger, so §3(a) forced completion is not needed.

Status: val only, shards_b012, pilot scale. The paper's numbers come from the freeze build on shards_full (D-032).
