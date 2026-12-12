# Does program supervision add information beyond measuring the training drawings?

The [paired readout](pair-readout.md) has two sources for training labels. We compare them under the same [joint projection](protected-projection.md), including a matched distribution head for the amount. This changes the source of both the role and the magnitude together. It cannot separately attribute gains to either prediction.

## Fixed comparison

Use the 10,000 training inputs and all 500 development images. Keep the frozen plain generator, original drawings, stitch pairs, image features, match protocol and 10 mm whole-curve movement limit. The original four generation failures remain in the denominator. Geometry and program supervision share a generator trained without operation codes. The role heads use the same pair of 96-dimensional edge states and the same training schedule. Both methods use equality for every operation predicted to be ordinary, including ease. The equality control uses no predicted gathers. Independent reference declarations enter scoring only.

For measured supervision, an absolute length difference of at most 1 mm gives equality. Otherwise use the longer side as the donor and label it a gather if its ratio to the shorter side is at least 1.10. Treat smaller ratios as ease. The 0.1 mm length floor and the classes are unchanged from the original readout. For program supervision the source of direction and ratio is the construction program.

Both conditional heads use the same 129 log-spaced ratios from 1.10 through 3, linear interpolation for target mass, and the median of the predicted distribution for solving. Keep all 24 measured gathers above 3 at the final bin. Each epoch includes all 56,552 measured or 55,096 declared gather targets. Training preserves the archived permutation, initialization, optimizer and 18-epoch schedule. We first reproduced the program loss history and every parameter of the archived program head exactly.

The first training attempt found that 304–308 batches per epoch contained measured gathers versus 297–299 with declared gathers. An update-count check stopped that run before inference. We then kept the original batch order, removed empty batches and merged the adjacent pair with the fewest combined gather labels until the measured schedule matched the program update count in each epoch. Ties use the earliest pair. Both runs used 5,366 optimizer steps. Their batch boundaries and counts of supervised operations differ. The measured predictor receives no program labels in its loss. The step budget comes from the original training run.

## What a single threshold can recover on the training drawings

We checked all 301,662 stitch opening actions, excluding padding, panel actions and closing actions. For this diagnostic we collapse ease and equality into one ordinary class, keep the direction of gathers and ignore their magnitude when scoring. The [training table](../reports/gather_threshold_train_10000.csv) records missing, spurious and reversed gathers separately. A reversal is one error.

| Decision rule | False gathers | Missed gathers | Reversals | Total disagreements |
|---|---:|---:|---:|---:|
| Measured at 1.10 | 3,480 | 2,024 | 583 | 6,087 |
| Best training threshold | 3,687 | 1,117 | 589 | 5,393 |

For the second row only, use program labels to choose the threshold on the same training set. Keep the 1 mm equality test, the measured direction and the stored float32 log ratios fixed. Begin with no gathers. In descending order, switch each group of tied ratios together. Each ordinary operation adds one error. Each correctly directed gather removes one. A reversed gather changes a miss into a reversal and leaves the error count unchanged. Include the initial choice and take the highest threshold at the lowest cost. The optimum was approximately 1.09745946. This bound applies only to this one-parameter decision family on these stored labels. Neither prediction model used the fitted threshold.

Among the 2,818 gathers declared at 1.10, misses fell from 923 to 107. Overall errors fell by only 694 because other groups changed as well. This analysis identifies potential supervision differences. It does not show that an image predictor can recover the declarations or that a richer geometry-based method would fail.

## Evaluation

If the measured model predicts no gathers, reuse the equality solution. For every other valid design, predict amounts again even when the role predictions coincide. Keep the initial projection and subsequent joint result. Check that the joint step retains every passing predicted rule from the first projection. Score independent violations at the original addresses and rematch the final result for stitch F1, panel IoU and whole-design verification. Report separate results for reference topologies present and absent in training. The paired sign sensitivity groups binary outcomes by reference topology. The model comparison is exploratory because these development inputs have informed earlier decisions.

The first [eight drawings](../reports/measured_joint_8.csv) had 136 matched seams. Equality, measured and program supervision yielded 27, 28 and 27 independent violations respectively. None verified. The pilot checks the evaluation path only.

## Reproduction

Use the environment and private paths from [the joint projection](protected-projection.md) and complete its grading first. Run in Bash at the repository root. The project command has no reference argument. The score command requires a sealed projection manifest.

```bash
set -e
export PYTHONPATH="$PWD/scripts:$PWD:$HOME/GarmentCode" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d="$OUT/anonymous/full"
r="$d/readout"
u="$r/distribution"
j="$u/protected"
m="$u/measured"
cpu=$(python -B -c 'import os; print(min(os.sched_getaffinity(0)))')
py=(nice -n19 taskset -c "$cpu" python -B)
base=("$FEATURES" "$d/data" "$d/fit" "$d/plain")
inputs=("$d/plain_pred" "$r/pred" "$d/plain_score" "$r/free" "$u/pred" "$j/solve" "$j/grade")
for part in pilot full; do
  flag=""
  if [ "$part" = pilot ]; then flag=--small; fi
  "${py[@]}" scripts/audit_gather_threshold.py "$d/data" "$m/threshold/$part" $flag
  "${py[@]}" scripts/train_measured_distribution.py "${base[@]}" "$u/fit" "$m/$part" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/evaluate_measured_distribution.py project "${base[@]}" "$d/plain_pred" "$r/pred" "$m/full" "$m/solve" $flag
  "${py[@]}" scripts/evaluate_measured_distribution.py score "$PAIR" "$REF" "${inputs[@]}" "$m/solve" "$m/grade" $flag
done
```

## Development comparison on 500 images

The [full results](../reports/measured_joint_summary_500.csv) keep all four failed generations in the denominator. Violation counts refer only to 8,187 independently matched stitches on 496 valid drawings. Only 141 inputs have a complete original correspondence.

| Training source | Violations | T2 | Verified | Exact and verified | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Equality | 1,529 | 82 | 43 | 23 | 0.670588 | 0.660657 |
| Measured geometry | 1,464 | 99 | 59 | 39 | 0.673291 | 0.662943 |
| Program | 1,454 | 100 | 60 | 40 | 0.673073 | 0.660034 |

Against measured supervision the program arm gained one verified design, with no losses. Only one reference topology contributed to this difference. The [paired results](../reports/measured_joint_contrasts_500.csv) give a mean difference of −0.020 violations per input (95% design bootstrap interval −0.064 to +0.024). The IoU difference was −0.000217 (−0.000672 to +0.000197) and the stitch F1 difference was −0.002910 (−0.007775 to +0.001779). The measured arm itself gained 17 verified designs and lost one relative to equality. A sign test flipping differences by topology gives p = 0.5 for that contrast.

The [role audit](../reports/measured_joint_roles_500.csv) found 690 correct directed gathers under program supervision and 666 under measured supervision. The two heads made 20 and 35 reversals and 187 and 186 false gather proposals respectively. Unmatched proposals numbered 1,523 and 1,494. At matched addresses the program arm [fixed 30 gather errors and introduced 23](../reports/measured_joint_seams_500.csv). Four net recoveries came from 112 gathers at 1.10 and three from the other 760. It also fixed 50 ordinary errors and introduced 47.

Of 111 designs with topology absent from training, only five had complete original correspondence. None verified under any policy. Equality gave 408 violations, measured supervision 426 and program supervision 436. Nine of the ten additional errors of program over measured were on ordinary seams. The improvement over equality on the whole development set therefore does not establish the necessity of program labels or generalization to new topology.

## Separating role and amount supervision

Use four combinations on the same 500 drawings. In the tables, `median_count` uses both program heads and `measured` uses both geometry-trained heads. For mixed names the first word gives the source of the role predictor. The second gives the source of the amount predictor. Each contrast switches one component to program supervision. A negative difference in the independent error count favors the program component.

The two role heads agree on all directed gather locations on 348 valid designs. Of these, 146 have no predicted gathers. If the role lists coincide we can reuse the result with the requested amount head, since the latter reads only the frozen edge features and their orientation. If a role head proposes no gathers we reuse equality. A failed drawing inherits the recorded failure. Every other mixed prediction requires a new projection and rematch. Reuse checks both positions and directions before comparing ratios.

After completing the previous commands, continue in the same Bash session.

```bash
c="$m/cross"
for flag in --first ""; do
  "${py[@]}" scripts/cross_gather_supervision.py project "${base[@]}" "$d/plain_pred" "$r/pred" "$u/fit" "$m/full" "$c/solve" $flag
  "${py[@]}" scripts/cross_gather_supervision.py score "$PAIR" "$REF" "${inputs[@]:0:4}" "$j/grade" "$m/solve" "$m/grade" "$c/solve" "$c/grade" $flag
done
```

The [first eight cases](../reports/cross_gather_8.csv) required two fresh solves per mixed combination.
