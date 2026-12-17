# Allocating extra length changes verification more than joint success

The [timing study](typed-construction.md) and the [allocation study](supported-rematch.md) each used the same 500 image-conditioned development plans. All drawings and projections succeeded numerically. Each initial drawing was independently matched to the target. Verification requires complete matching, directed seam residuals within 3 mm, cutting checks, stable rematching and T2. Joint success also requires recovery of every independent instruction within tolerance and compliance with the predicted program. The final 10 mm per-vertex limit applies from each newly constructed drawing. For Early the mean maximum displacement from Free to the new drawing was 30.674 mm. This is a generation comparison.

![Seam differences at fixed addresses and independent verification after rematching](../paper/allocation.svg)

## When to apply an instruction

The four timing rows in the middle use exactly the same final Typed instructions. Separate and Equal keep their own original final requests. Mode uses training modes at both steps. Counts include all failures. The T2 checker can accept incomplete drawings. In particular, Equal attains the highest T2 count but the lowest verification count.

| Drawing | Complete | T2 | Strict | Verified | Program recovered | Joint | Cut failures | IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 184 | 181 | 118 | 115 | 61 | 60 | 80 | .7410 | .7694 |
| Equal | 186 | 229 | 100 | 96 | 42 | 41 | 93 | .7277 | .7681 |
| Early | 184 | 163 | 115 | 101 | 95 | 92 | 83 | .7405 | .7744 |
| NoEase | 181 | 178 | 118 | 114 | 94 | 91 | 85 | .7401 | .7753 |
| EqualStart | 186 | 176 | 115 | 111 | 93 | 88 | 89 | .7335 | .7699 |
| SeparateStart | 184 | 169 | 115 | 112 | 94 | 90 | 80 | .7408 | .7663 |
| Mode | 183 | 148 | 107 | 99 | 89 | 86 | 84 | .7373 | .7671 |

Early versus NoEase gained one joint success and lost none (+0.2 percentage points, 95% design interval 0 to +0.6, group interval 0 to +0.66). That single gain had a changed correspondence. Among the 481 unchanged assignments both had 91 joint successes on the same designs. Early gained two verifications and lost 15 across all 500 (−2.6 points, −4.2 to −1.0 by design and −4.99 to −0.43 by group). All 15 losses occurred on unchanged assignments. The [fixed-address audit](construction-anchor-results.md) traced the added length violations to incorrectly predicted instructions. Against Mode, Early gained eight and lost two joint successes (+1.2 points, 0 to +2.4 by design, 0 to +2.62 by group). Neither [adoption test](../reports/construction_gate.csv) passed.

Changing the final program alone on Equal drawings increased joint success from 41 to 88 but decreased T2 from 229 to 176. Only 198 of 500 EqualStart outputs met all their own instructions, compared with 475 for Early and NoEase. The coordinate proposal and the program that will be executed must be evaluated together.

[All scores](../reports/construction_scores.csv) · [Paired intervals](../reports/construction_pairs.csv) · [Mapping and joint transfers](../reports/construction_maps.csv)

## A controlled comparison of where to put excess

These four additional schedules all retain the same Typed program at final projection. Supported uses a lower quantile of the amount allowed by the predicted direction and the empirical training limits. Uniform targets the same total initial excess in each design. The Role control uses only direction and type confidence. Frequency uses training proportions for the selected bundle. The recipes were [fixed before the new draws](supported-ease.md).

| Allocation | Complete | T2 | Strict | Verified | Program recovered | Joint | Cut failures | IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supported | 182 | 169 | 118 | 112 | 95 | 92 | 83 | .7402 | .7756 |
| Uniform | 182 | 168 | 116 | 106 | 95 | 92 | 84 | .7402 | .7753 |
| Role | 183 | 167 | 118 | 109 | 95 | 92 | 83 | .7402 | .7755 |
| Frequency | 182 | 172 | 119 | 115 | 95 | 92 | 83 | .7401 | .7757 |

* Compared with Uniform, Supported gained six verifications and lost none (+1.2 points, +0.4 to +2.2 by design and +0.38 to +2.25 by group). The initial correspondence agreed for 499 designs. All six gains came from directed length checks on unchanged assignments. Joint successes were identical. Mean IoU changed by −.000033 and stitch F1 by +.000327.
* Against Early, Supported gained 12 verifications from length checks and lost one to incomplete matching (+2.2 points, +0.8 to +3.6 by design and +0.42 to +4.44 by group). Against NoEase, it gained one on changed matching and lost three on length checks. It lost three against Frequency with no gains. The gain over Uniform therefore supports targeted placement at the chosen budget. It does not establish superiority to holding back more excess.
* The [decision checks](../reports/independent_allocation/allocation_gate.csv) passed for Uniform and Early only. Keep the existing baselines. The comparison provides no evidence of a joint advantage. On 111 targets with unseen signed contours, all six ease variants verified the same six and reached joint success on the same six, with only one exact joint success per variant. An unseen contour in this split does not establish coverage outside the component library.

[Independent scores](../reports/independent_allocation/allocation_scores.csv) · [Paired intervals](../reports/independent_allocation/allocation_pairs.csv) · [Failure attribution](../reports/independent_allocation/allocation_maps.csv)

All intervals use 10,000 paired percentile resamples with seed 1212, once by design and once over 325 exact signed-contour groups. Development testing and multiple comparisons limit inference. No reserved test result enters the analysis.

## Could an ideal selector help?

Across eight schedules with the same final program, 197 designs had complete assignments under at least one choice, 95 recovered all instructions under some choice and 92 reached joint success under some choice. The corresponding common counts were 174, 93 and 88. Each upper bound uses references and can choose its own schedule. The best fixed policy already reached the joint ceiling. Verification ranged from 95 common to 116 attainable, with Frequency alone at 115.

A [blind fallback](selection-ceiling.md) retained NoEase when its output was clean and followed the predicted instructions. It switched three times, reducing cutting failures from 85 to 82 with 114 verifications and 91 joint successes. The one remaining joint opportunity required a different initial correspondence. No selector over these eight saved outputs could gain even one joint success over the best fixed policy. This is a bound for this menu and these outputs. It leaves open changes to panel generation, pairing and instruction prediction. We stop tuning the allocation schedule.

[Bounds](../reports/selection_bounds.csv) · [Blind choices](../reports/selection_choices.csv) · [Decision](../reports/selection_gate.csv)

## Replay and verification

Use the [timing replay](typed-construction-replay.md) and [ease replay](construction-anchor-results.md#replay). Seal the choices before consulting full scores. On a fresh run the blind choice can run as soon as the supported drawings are sealed. It has no grading input.

```bash
twice scripts/select_construction.py "$star"
# After full independent grading and the two summaries
twice scripts/selection_ceiling.py "$star"
nice -n19 "$py" -B scripts/summarize_typed_construction.py "$star" --published
nice -n19 "$py" -B scripts/verify_independent_allocation.py "$star"
nice -n19 "$py" -B scripts/selection_ceiling.py "$star" --published
python -B scripts/plot_allocation.py
```

Use the dedicated verifier for the independent allocation tables. The original summary wrote an internal filename already used by an older public study. All four new tables are together under `reports/independent_allocation/`. The verifier recomputes them from sealed rows and compares both copies without overwriting the older tables.
