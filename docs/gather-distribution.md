# Directed gather amounts under a fixed projection

## Question

When the generator predicts which seam to gather and which side to shorten, can it infer how much cloth to add? We separate magnitude prediction, deformation and independent verification. Start with the [bounded plain generator and two directed readouts](pair-readout.md). Keep all 500 development images, 496 parsed drawings, 8,187 matched operations and the same 10 mm whole-curve displacement limit. We leave the four failed generations in the denominator. All analyses here are exploratory.

## Diagnostic with privileged ratios

For each of the two training heads, replace only the magnitude of a predicted gather with its independently declared ratio when both the unordered edge pair and the direction match a reference gather. Replace all such magnitudes in a drawing simultaneously, including those outside the isolated feasibility bound. Keep reversed and missing gathers, false positives and unmatched stitches as predicted. Rebuild the bounded solution from the original geometry. The test changes information supplied to the solver and cannot be used for inference or claimed as an achieved model result.

| Head | Drawings changed | Amounts changed | Verified before | Verified after | Exact and verified after |
|---|---:|---:|---:|---:|---:|
| Program | 180 | 639 | 58 | 64 | 42 |
| Measured | 189 | 656 | 54 | 63 | 41 |

The [additional passes](../reports/substitute_amount_summary_500.csv) all occurred on previously seen topologies. Neither arm lost a verified design. Neither arm verified a design among the 111 unseen cases. The separate [matched-seam table](../reports/substitute_amount_seams_500.csv) uses the original pre-solve correspondence. "Correct" restricts the reference group to correctly directed predicted gathers that pass the independent length-interval screens. It does not require correct magnitude.

For the program head, 311 of the 388 correctly directed nonmodal gathers in that subset were outside tolerance. Substitution recovered 176 and spoiled four, leaving 139 outside tolerance on the revised drawings. The net gain per development design was 0.344 passing seams (95% paired bootstrap interval 0.268 to 0.422). Among 7,315 ordinary seams, 44 recovered and 35 regressed. Only three of the 139 remaining violations fail a single-seam minimum-radius check that includes contour closure. This check omits every other seam and cutting constraint.

## Replication

Use Bash from the repository root with the frozen inputs and environment from the [paired readout](pair-readout.md). Finish the constant-ratio study including full rematching first. All output directories must be fresh and under the research user's home. Each case number follows the sealed development manifest. Keep records, drawings and model weights on the server.

```bash
set -e
d="$OUT/anonymous/full"
r="$d/readout"
m="$r/modal"
z="$r/amount"
inputs=("$d/plain_pred" "$r/pred" "$d/plain_score" "$r/free" "$m/pred" "$m/score")
for flag in --first ""; do
  python -B scripts/substitute_gather_amount.py "$PAIR" "$REF" "${inputs[@]}" "$z/substitute" $flag
done
for stage in first all; do
  flag=""
  if [ "$stage" = first ]; then flag=--first; fi
  python -B scripts/audit_gather_conflicts.py "${inputs[@]}" "$z/substitute" "$z/conflicts/$stage" $flag
done
```

### Preserving existing passes

For each residual correctly directed gather, minimize the largest whole-curve displacement while enforcing the target and the operations that already pass on the substituted drawing. Protect either the predicted operations after substitution, the independent reference operations on their original matches, or the union of both. Repeated constraints are removed only if identical. A separate test adds all residual targets of a given group in the drawing at once. See the [conflict table](../reports/substitute_amount_conflicts_500.csv). A failed cut check on a minimum-radius solution leaves the existence of other clean solutions unresolved.

```bash
for stage in first all; do
  flag=""
  if [ "$stage" = first ]; then flag=--first; fi
  python -B scripts/maximize_gather_subset.py "${inputs[@]}" "$z/substitute" "$z/conflicts/all" "$z/subset/$stage" $flag
done
```

The subset pilot uses the first four affected designs. The full run takes all affected designs in the 500-case manifest. The linear feasibility test uses 3 mm residuals and a 10 mm L1 radius, allowing 0.00001 mm numerical tolerance in the reconstructed witness. These feasibility checks are distinct from the strict original scoring pipeline. The direction of sewn edges remains fixed, and free straight edges can turn. The tests check new cutting defects relative to the original generation and exclude newly degenerate edges. This diagnostic cannot be run as a generator since it uses reference assignments and magnitudes.

For the 139 nonmodal residuals on 59 designs, protecting both sets allows 124 repairs one at a time. All targets together fit on 30 designs. On 29 designs we found a minimum-radius solution without additional cut failures. Only five of the 139 individual residuals passed at the original solver's full step before any backtracking. Starting with feasible singletons, we search subsets in descending size. The first feasible size is optimal for the linear problem. We keep looking within that size until we find a clean witness or exhaust it.

The [maximum subset table](../reports/substitute_amount_maximum_500.csv) uses size zero for the aggregate. At most 102 of the 139 can pass simultaneously in this family while preserving both sets of already passing operations. The search found witnesses without new cutting defects for 100 of these. Thirty drawings admit all of their residual targets, 23 admit a proper nonempty subset, and six admit none. A per-seam feasibility count would overstate simultaneous recovery by 22. These bounds concern the protected matches on this drawing, with privileged information. They do not imply that the remaining seams can be located by a learned model.

## Predicting a distribution on declared amounts

This approach uses the general idea of distributional regression studied by [Imani and White, ICML 2018](https://proceedings.mlr.press/v80/imani18a.html). The trained head predicts the conditional probability of 129 log-spaced ratio values spanning 1.10 to 3.00. The endpoints reflect the training range. We interpolate each training declaration between adjacent grid points in log space, then minimize soft-label cross entropy. Training uses 55,096 directed gather annotations from 10,000 training designs. The 20,737-parameter 192 → 64 → 129 network takes the frozen donor and receiver edge states in that order. Training uses the annotated direction. Generation uses the original program predictor's own locations and directions on the plain model's free image generations.

We keep the original AdamW settings, seed, order and 18 epochs. A batch with no training gathers supplies no update. The head is additional computation, so the clean comparison of the decision rule uses two decoders of the very same checkpoint. The 128-training-example pilot generated no predicted gathers across 32 images. We therefore tested both paths on the first eight full-model development images before extending to 500.

Let the predicted receiver length on the initial drawing be $L$. If projection realizes candidate $a$ exactly and leaves that receiver unchanged, then the residual for true ratio $b$ is $L|a/b-1|$. The median decoder selects the first ratio at which the cumulative probability reaches one half. The band decoder maximizes the predicted probability mass satisfying $L|a/b-1|\leq 3$ among grid candidates, breaking ties by distance in grid indices to the median, then by lower index. The window is asymmetric. Shared constraints can change $L$ and prevent exact projection, so this decision criterion is a proxy. It has no access to reference geometry or declarations.

```bash
for part in pilot full; do
  d="$OUT/anonymous/$part"
  r="$d/readout"
  u="$r/distribution"
  args=("$FEATURES" "$d/data" "$d/fit" "$d/plain")
  python -B scripts/train_gather_distribution.py "${args[@]}" "$u/fit"
  for flag in --first ""; do
    python -B scripts/predict_gather_distribution.py "${args[@]}" "$d/plain_pred" "$r/pred" "$u/fit" "$u/pred" $flag
  done
done
for flag in --first ""; do
  python -B scripts/score_gather_distribution.py "$PAIR" "$REF" "${inputs[@]}" "$u/pred" "$u/grade" $flag
done
```

## Outcomes

344 images contain at least one predicted gather. Of 2,420 predicted gathers, the decoders selected different ratios for 2,317. The [conditional comparison](../reports/gather_distribution_amounts_500.csv) uses 690 matched, correctly directed predicted gathers, including those excluded by the isolated feasibility screen above. The larger [seam comparison](../reports/gather_distribution_seams_500.csv) includes all 872 matched reference gathers, including missing and reversed predictions. Whole-design [outcomes](../reports/gather_distribution_summary_500.csv) and [contrasts](../reports/gather_distribution_contrasts_500.csv) include all 500 designs.

| Rule for selecting amount | Within proxy tolerance / 690 | Passed after projection / 690 | Failed / 872 | Verified / 500 | T2 / 500 | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original program head | 182 | 166 | 693 | 58 | 97 | 0.6729 | 0.6635 |
| Constant 1.10 | 128 | 139 | 722 | 60 | 98 | 0.6707 | 0.6591 |
| Distribution median | 215 | 189 | 669 | 60 | 99 | 0.6731 | 0.6602 |
| Distribution band | 227 | 181 | 677 | 59 | 98 | 0.6726 | 0.6621 |

The band rule improved the proxy by 12 over the median but lost eight after projection. Over all matched gathers it fixed 39 and harmed 47 relative to the median. The paired change in passing gathers per design was −0.016 (95% interval −0.060 to 0.030). Choosing the predicted tolerance band independently for each seam did not resolve the joint geometric constraint.

The median fixed 47 and harmed 23 relative to the original program head. The interval for net passing gathers per design was 0.004 to 0.098. Half the 24 net gains came from the 112 gathers with ratio 1.10. On 760 other gathers the interval was −0.018 to 0.072. The median gained two verified designs with no losses (two-sided sign test p = 0.5). Mean IoU changed by +0.000194 (−0.000062 to 0.000459), and mean rematched F1 by −0.003274 (−0.006490 to −0.000225). Predictions share stitch connectivity. Geometric changes can still alter the evaluation match. Neither decoder verified any unseen design.

All intervals use 10,000 paired resamples of designs. Scaled table values use one million units per one. Sign tests omit ties. These are exploratory comparisons without corrections for topology clustering, repeated inspection or multiple testing. We retain the original program method as a control. The next solver test should evaluate candidate amounts on realized curves and protect already satisfied predicted operations, with the same displacement budget and independent match audit.
