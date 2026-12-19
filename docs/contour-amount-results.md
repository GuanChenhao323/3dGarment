# What can a generated role tell us about the number on a seam?

[Single-answer protocol](contour-conditioned-amounts.md) · [Numerical support](contour-amount-support.md) · [Mixture bound](amount-hull.md)

The 8B Program adapter generated the same boundaries and partners in every comparison. All experiments reuse the 500 development inputs. Of these, 32 failed generation and 126 had a complete nonempty correspondence with the reference. The remaining 342 returned a drawing with an incomplete correspondence, including 11 without a single match. Every complete-set count below retains the full denominator of 500. This is a numerical readout study on the model's own drawings. None of the new rows is a separate image generator.

We froze the discrete operation and donor provided by either the generator (Emitted) or the training address table (Procedure). The two numerical estimators share an index of 77,669 directed observations among 301,662 stitches on 10,000 training designs. Frequency chooses the training number covering the most training intervals at 3 mm. Contour weights those intervals by the proximity of both pre-solve arc lengths. Computation uses a weighted sweep over sorted candidate values. The solver starts from the original 8B drawing each time. There were 1,061 new projections after accounting for identical requests on the same drawing. The original 10 mm L1 limit per vertex, independent reference transfer and final rematching are unchanged.

## Why a discrete success can disappear at the numerical test

On the 126 completely matched drawings Emitted recovered every operation and donor on 96 images and Procedure on 83. A [separate study of repeated generated graphs](paired-program-peer-results.md) identified 185 unordered pairs with mutually incompatible target instructions at the same generated addresses. Emitted got every type and side right on both garments in 41 of those pairs. These pairs involve just 29 different images. A correct role on each design need not be the same role on both designs. The numerical question is whether each prediction satisfies its own target.

![Instruction recovery and pair coverage](../paper/amount_hull.svg)

None of the four individual estimators recovered the complete numerical requirements on both sides of any of those pairs. Even allowing a different source to supply each stitch, at most one pair can pass using these four numbers. The figure reports instruction agreement before applying geometric verification.

## Support and ranking

[All candidate counts](../reports/carc_support.csv). We held the type and donor fixed. After selecting one number we removed the training observations already covered, then selected again from the same candidate values. In the table a larger menu permits the reference to choose independently per address. Only width one represents unaided prediction. The Procedure counts in the pair columns use the same 41 pairs selected by Emitted role correctness.

| Role source | Reader | One number | Two | Four | Full training pool | Unrestricted | Pairs at four | Pairs with full pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Emitted | Frequency | 72 | 75 | 78 | 89 | 96 | 11 | 21 |
| Emitted | Contour | 72 | 75 | 77 | 89 | 96 | 6 | 21 |
| Procedure | Frequency | 68 | 70 | 72 | 80 | 83 | 5 | 7 |
| Procedure | Contour | 69 | 71 | 72 | 80 | 83 | 3 | 7 |

The full training pool is the first supported address group for the frozen role. A different pool could contain different numbers. On Emitted roles the gap from 72 to 96 partitions into 17 programs that have an acceptable training number at every stitch but fail with the top prediction, and seven that lack at least one acceptable number in the pool. Four Frequency choices retain only 11 of the 21 possible pairs. These counts give separate reasons to reconsider the candidate ranking and the numerical support.

## Which numbers are beyond interpolation?

Consider a stitch whose predicted type and donor are correct. Denote the proposed numbers by $v_i$ and the reference acceptance interval by $I$. Any convex combination is in $[\min_i v_i,\max_i v_i]$. Conversely, if this interval intersects $I$, the closest point in the interval to the target is acceptable. It is the linear interpolation between the two extremes, or the common value when they coincide. These choices can be made separately for every stitch. This proves an exact ceiling on complete numerical recovery for this class of estimators. We [verified each interpolation](../scripts/bound_amount_hull.py) using rational arithmetic on the stored numbers. A shared network may achieve less.

We considered [all 15 nonempty subsets](../reports/carc_hull.csv) of Emitted (E), a clipped and rounded readout of the original directed arc lengths (M), Frequency (F) and Contour (C). The full convex range could recover 84 programs and 17 pairs. Dropping Contour leaves 83 programs and the same pair count. The training pool and the convex range are different sets of numbers. Neither test imposes an additional requirement that the chosen operations can be geometrically executed.

On the 96 role-correct designs, [35 of 155 gather requests and four of 127 ease limits](../reports/carc_range.csv) were outside the range of all four estimates even with tolerance. Nineteen gathers required a higher number and 16 a lower one. All four missed ease limits required lower values. These are distinct drawing-address occurrences. Restricting to the 29 designs involved in the selected pairs leaves 27 missed gathers and four missed ease limits. The 17-pair ceiling falls below the threshold of 21 for training a convex gate. We stop that approach. The bound allows extrapolation and new predictors to be studied separately.

## Executed predictions

A row with a plus sign keeps the roles from the first method and applies the numerical estimate from the second. Each row evaluates 500 scheduled inputs. Hits count correct individual instructions among 7,632 matched stitches. Full requires every reference instruction and a complete initial match. Own checks compliance with the method's own requests. Joint requires Full, Own and independent verification. Fixed and harmed counts are changes to matched seams relative to the unmodified drawing. No additional solver or relation rejections occurred.

| Policy | Hits | Full | T2 | Verified | Own | Joint | Cut failures | Fixed | Harmed | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal | 6378 | 32 | 96 | 59 | 117 | 32 | 50 | 347 | 143 | 0.6703 | 0.6129 |
| Procedure | 6604 | 64 | 104 | 73 | 154 | 58 | 30 | 296 | 59 | 0.6719 | 0.6097 |
| Emitted | 6557 | 67 | 108 | 76 | 156 | 64 | 38 | 332 | 140 | 0.6712 | 0.6105 |
| Procedure + Frequency | 6620 | 68 | 104 | 71 | 148 | 58 | 25 | 308 | 60 | 0.6719 | 0.6079 |
| Procedure + Contour | 6622 | 69 | 105 | 72 | 190 | 59 | 36 | 304 | 52 | 0.6717 | 0.6065 |
| Emitted + Frequency | 6590 | 72 | 105 | 72 | 152 | 62 | 35 | 353 | 91 | 0.6713 | 0.6096 |
| Emitted + Contour | 6585 | 72 | 105 | 73 | 193 | 63 | 39 | 319 | 100 | 0.6715 | 0.6088 |

**Primary result.** Under Emitted roles, Contour gained two full instruction sets and lost two relative to Frequency, a difference of 0.0 percentage points with a paired 95% interval of −0.8 to +0.8. Compared with the unmodified model, it gained six and lost one full instruction set but gained one and lost four independent verifications. Joint success fell by one. The model satisfied its own requests on 37 additional designs. That improvement does not carry over to the independent check. We retain the original Program predictions.

**Holding the numerical rule fixed.** Replacing the Procedure roles with Emitted roles improved joint success from 58 to 62 with Frequency and from 59 to 63 with Contour. In both cases there were four gains and no losses. Independent verification gained just one design in each comparison. The role includes both type and physical donor. A different role can change the pool used for the number. Equal numerical estimators do not imply equal numerical values.

A [post hoc overlap check](../reports/carc_overlap.csv) establishes that the four joint gains are exactly the same four designs in the two contrasts. They belong to four generated graph keys, two occurring more than once. All four also occurred among the six original Emitted gains over Procedure. For independent verification the two contrasts also gained the same one design. These comparisons therefore do not constitute independent replications. Under the same two estimators Emitted roles increased the number of cutting failures by ten and three, respectively. They recovered 30 and 37 fewer individual requests. The result does not establish a general advantage over the address table or a gain in fidelity.

**Training support.** The [address audit](../scripts/check_amount_backoff.py) checked every operation list against the source roles. Among 2,897 Emitted directed requests, 2,176 used the sized key, 330 the named key and 83 the anonymous boundary words. The remaining 308 used only the type. All 2,962 Procedure requests had a more specific match. Contour changed 2,500 numbers on 323 Emitted drawings. Frequency changed 2,504 on 323. These totals include unmatched generated stitches.

## Reproduction and checks

Use the [8B development receipts](paired8-results.md#reproduction) and the [paired program exchange](paired-program-peer-results.md#reproduction-and-tables). The latter supplies a historical independent transfer for the two retrospective diagnostics. It is never used in selecting or projecting numbers. Use a private study folder. Only training data, completed development predictions and the matching address projection enter the new fit and prediction programs.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/venvs/sewable/bin/python"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
q="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$q/validation_0bdd7f0f"
addr="$q/address_65cde9b2/canonical_fd036c34"
draw="$addr/inputs/generated"
look="$addr/grade/generated"
out="$q/conditional_amounts"
export CUDA_VISIBLE_DEVICES=""
twice() {
  nice -n19 "$py" -B "$@" --first
  nice -n19 "$py" -B "$@"
}
twice scripts/fit_contour_amounts.py "$q/paired" "$out"
twice scripts/project_contour_amounts.py "$val" "$draw" "$out"
nice -n19 "$py" -B scripts/check_amount_backoff.py "$out" "$draw"
twice scripts/grade_contour_amounts.py "$val" "$refs" "$draw" "$look" "$out"
twice scripts/audit_contour_support.py "$val" "$draw" "$q/peers_2e1b8066" "$out"
twice scripts/bound_amount_hull.py "$val" "$draw" "$out"
nice -n19 "$py" -B scripts/check_contour_overlap.py "$out" | cmp - reports/carc_overlap.csv
```

For an existing study, run each of the grade, support and hull scripts once with `--published`. This checks the sealed per-design records against the aggregate tables. The support audit also compares every width-one result to the independent numerical grade. Rebuild the figure with `python -B scripts/plot_amount_hull.py`. The first training stage uses 128 inputs. The later pilots use ranks 1–8 from the same 500 inputs. All stage hashes are recorded in the [daily log](../reports/daily/2026-12-20.md).

The [score table](../reports/carc_scores.csv) sums each column over all inputs. Divide the two sums of per-design parts-per-million scores by 500 million to recover mean IoU and F1. [Paired contrasts](../reports/carc_pairs.csv) use 10,000 design bootstrap samples with seed 1212. For the cut-failure indicator, a positive difference means more failures. [Pair counts](../reports/carc_conflicts.csv) are descriptive, with distinct image counts to expose reuse.
