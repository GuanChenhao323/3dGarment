# F1 val: stitch arc lengths in the geo2con input (D-030 §4, D-035)

F1 = f3ii (carry_declared, shards_b012, D-025 labels, seed 0, 3 epochs) with `stitch_lengths_in_input: true`: every
input stitch carries both edge arc lengths in mm. The targets are identical to f3ii record by record (same 9,891 / 502
ids). Trained on visible GPU 1, 03:35–13:49 EST 4 Nov, 930 steps; val generated 13:49–18:22 EST on the same card, 502
records, the same 502 prompts as every other arm. Graded 19:57 EST with `scripts/ablation_grade.py`, views
a = `sft/legacy25/sft.val.jsonl`, b = `sft/f3ii/sft.val.jsonl`, rules `shards_b012/shards`. Files on the server:
`abl/f1/grade_v2.json` (paired against f3ii) and `abl/f1/grade_v2_vs_seed0.json` (paired against seed 0).
Paired differences are F1 minus the other arm, with 95 % paired bootstrap intervals over records.

## 1. Plan §4 criteria, F1 against f3ii, view b

| criterion | threshold | f3ii | F1 | F1 − f3ii [95 % CI] | result |
|---|---|---|---|---|---|
| gather residual ≤ 3 mm share | +10 pp | 0.306 | 0.939 | +63.29 [+59.25, +67.25] | pass |
| gather type recall | not > 2 pp lower | 0.884 | 0.978 | +9.40 (level) | pass |
| overall precision | not > 1 pp lower | 0.891 | 0.984 | +9.36 [+8.39, +10.35] | pass |
| overall recall | not > 1 pp lower | 0.891 | 0.985 | +9.42 [+8.46, +10.40] | pass |
| guard (a), GT ease with ratio > 1.08, recall | not > 5 pp lower | 0.553 (n 161) | 0.851 (n 161) | +29.81 [+16.40, +43.25] | pass |
| guard (b), carried gather recall | not > 5 pp lower | 0.327 (n 162) | 0.340 (n 162) | +1.23 (level) | pass |
| carried gather, type kept gather (no criterion, D-037) | | 0.938 (152 / 162) | 0.815 (132 / 162) | −12.3 (level) | signal |

Guard (b) is full recall (type and factor). It stayed level because the factor is right more often, while the type
alone moved toward the length ratio on the carried gathers, where declaration and geometry disagree (gather→ease
10 → 28). D-037 keeps the pass as written and treats the type movement as the signal the guard was built for.

The same rows in view a: precision 0.882 → 0.976 (+9.35 [+8.39, +10.33]), recall 0.896 → 0.992 (+9.55 [+8.59,
+10.56]), gather ≤ 3 mm share 0.324 → 0.973 (+64.96 [+60.86, +68.87]), guard (a) 0.597 → 0.919 (n 149, +32.21
[+17.92, +46.62]).

## 2. Descriptive rows (n only, no criterion)

| row | view | f3ii | F1 |
|---|---|---|---|
| GT gather with ratio ≤ 1.08, recall | a | 0.000 (n 3) | 0.667 (n 3) |
| GT gather with ratio ≤ 1.08, recall | b | 0.320 (n 50) | 0.320 (n 50), paired 0.0 [−34.9, +35.3] |
| carried ease recall | b | 0.000 (n 15) | 0.000 (n 15) |
| carried seam_equal recall | b | 1.000 (n 99) | 1.000 (n 99) |
| agree share with the 1.08 threshold | a | 0.849 (3,172 decisions) | 0.951 (3,266) |
| agree share with the 1.08 threshold | b | 0.840 (3,349) | 0.946 (3,441), paired +10.57 [+8.06, +13.25] |

Agree share rose by about 10 pp, which D-035 names a warning sign. In the same records the recall on the subset where
the GT type disagrees with the threshold rose by 30 pp (guard a), so the model did not move to the threshold: a pure
threshold follower scores 0 on that subset (test `RatioGuardTest`). The agree share rises because ease and gather
recall rise overall and the GT itself agrees with the threshold for most relations.

Carried relations predicted type, view b (GT → pred): f3ii gather→gather 152, gather→ease 10, ease→gather 13,
ease→ease 2. F1 gather→gather 132, gather→ease 28, ease→gather 9, ease→ease 6, gather→seam_equal 2. F1 relabels more
carried gathers as ease. The carried gather recall still rose because the factor is right more often.

## 3. Per-type recall

| type | view | f3ii | F1 |
|---|---|---|---|
| seam_equal | b | 0.985 | 0.999 |
| ease | b | 0.589 | 0.923 |
| gather | b | 0.451 | 0.937 |
| mirror | b | 0.998 | 0.998 |
| dimension | b | 0.988 | 0.988 |
| dart | b | 1.000 | 1.000 |
| ease, original relations | b | 0.597 (n 1,128) | 0.935 |
| gather, original relations | b | 0.460 (n 2,190) | 0.981 |

Ease paired +33.42 [+27.41, +39.56] pp, gather +48.55 [+43.69, +53.59] pp (view b).

## 4. Seam level (D-033 b), share of program rules with every stitch relation correct

| arm | view | rules | all | size ≥ 2 | 1 | 2 | 3 | 4–9 | ≥ 10 |
|---|---|---|---|---|---|---|---|---|---|
| f3ii | a | 9,039 | 0.934 | 0.768 | 0.999 | 0.815 | 0.596 | 0.429 | 0.824 |
| F1 | a | 9,039 | 0.996 | 0.987 | 0.999 | 0.991 | 0.992 | 0.943 | 0.976 |
| f3ii | b | 9,145 | 0.930 | 0.758 | 0.999 | 0.804 | 0.610 | 0.408 | 0.815 |
| F1 | b | 9,145 | 0.991 | 0.970 | 0.999 | 0.975 | 0.985 | 0.902 | 0.964 |

Paired F1 − f3ii, view b: all +6.10 [+5.51, +6.70], size ≥ 2 +21.20 [+19.13, +23.43] pp. View a: all +6.14
[+5.54, +6.76], size ≥ 2 +21.92 [+19.73, +24.20] pp.

## 5. Against seed 0 (legacy25), view b

Precision +8.12 [+7.17, +9.14], recall +9.66 [+8.69, +10.72], gather ≤ 3 mm share +60.81 [+56.31, +64.94], format
rejection −12.15 [−15.14, −9.16] pp. The f3ii precision cost against seed 0 (−1.24 pp, D-034) does not carry over to
F1.

## 6. Costs and caveats

- Schema rejection 0.40 % (2 of 502) against f3ii 0.20 % (1), paired +0.20 [−0.40, +1.00] pp. Both F1 rejections are
  `gather_below_floor` (a gather factor under the schema floor); f3ii's one was `stitch_without_relation`.
- Clean parse 0.942 (summary.json).
- The shown lengths are exact to 0.1 mm, taken from the full-precision geometry. The vertex text is rounded to 1 mm,
  so lengths recomputed from it are off by up to about 1.3 mm on lines and curves, and by more on arcs (clean max
  14.9 mm, reports/ablation_f1_perturbed.md §1). So F1 adds precision the vertex text does not carry, besides saving
  the model the computation.
- The clean val cannot separate declared intent from a ratio reader (D-037). In the clean GT the type of an original
  relation mostly follows the two lengths (equal → seam_equal, up to 1.10 → ease, from 1.10 → gather), so a reader
  of the shown lengths with that 1.10 cut gets most of the ease and gather gains (rule row: ease 0.843, gather
  0.920). It does not get seam_equal (0.889, about 11 % of GT seam_equal stitches differ by more than 1 mm) or the
  carried relations, where F1 is above it (D-037 correction). Guard (a) uses a 1.08 cut and only
  excludes a 1.08 reader. Whether F1's declaration survives geometry error is tested on the perturbed val (D-037,
  reports/ablation_f1_perturbed.md).
- One seed only, as for every arm in this ablation. The F1 gains are 9 to 63 pp, against a seed floor of 0.7 to 3.0 pp
  (s1 − s0, view b).
