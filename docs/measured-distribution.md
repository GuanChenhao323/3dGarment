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

### Development results for the four combinations

All [four arms](../reports/cross_gather_summary_500.csv) used the same 8,187 matches with 141 complete original correspondences. With a program role and measured amount, 142 cases required fresh solutions. With a measured role and program amount, 145 did. The other cases followed the reuse rules above.

| Role | Amount | Violations | Verified | T2 | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|
| Measured | Measured | 1,464 | 59 | 99 | 0.673291 | 0.662943 |
| Measured | Program | 1,461 | 59 | 99 | 0.673287 | 0.661513 |
| Program | Measured | 1,464 | 60 | 100 | 0.672991 | 0.662124 |
| Program | Program | 1,454 | 60 | 100 | 0.673073 | 0.660034 |

Changing to the program amount head left [whole verification unchanged on every design](../reports/cross_gather_contrasts_500.csv) for either role predictor. Changing to the program role head recovered one design under each amount predictor, with no losses. All four paired 95% design bootstrap intervals for the mean difference in total violations included zero.

The [seam counts](../reports/cross_gather_seams_500.csv) show why the small aggregate advantage is hard to attribute. With program roles, replacing measured amounts with program amounts fixed a net two nonmodal gathers, one modal gather and seven ordinary seams. With measured roles it cost four nonmodal gathers while gaining one modal gather and six ordinary seams. A change in the ratio of a gather can also move a neighboring ordinary edge. On the 111 inputs with training-unseen topology the two mixed arms had 430 and 431 errors respectively for program and measured roles. None of the four arms verified any unseen design.

### Topology sensitivity for seam counts

The [grouped sensitivity analysis](../reports/cross_gather_topology_500.csv) is exploratory. We added it after inspecting the original measured versus program results. For each design, take the control's error count minus the method's error count, using the same independent matched addresses. Sum these differences within each of the 325 canonical reference topologies. Keep groups with zero difference. Test the absolute total by exactly enumerating the distribution of independent sign flips of group sums via integer convolution. The test assumes sign symmetry between the two methods within each group under the null. It preserves the weight of repeated designs. The column `drop_max_gain` subtracts the largest positive group from the total. No multiplicity adjustment was made.

```bash
for part in first full; do
  flag=""
  if [ "$part" = first ]; then flag=--first; fi
  "${py[@]}" scripts/audit_cross_topology.py "$PAIR" "$REF" "$d/plain_pred" "$m/grade" "$c/grade" "$c/topology/$part" $flag
done
```

The two program heads together recovered ten net passes over the two measured heads. Of the 325 groups, 34 favored program and 29 favored measured. The largest positive group contributed four net passes and the two-sided grouped sign p-value was 0.411. For nonmodal gathers the net gain was three, with 12 positive and 11 negative groups (p = 0.713). Against equality the program arm gained 109 modal and 63 nonmodal passes but lost 97 ordinary passes. The net effect across all seams was positive in 57 groups and negative in 55 (p = 0.166). The measured arm exhibited the same tradeoff. We see little support for preferring the program head based on the aggregate alone.

## Privileged joint projection

Two diagnostics preserve every original generated pair. Only matched stitches can receive privileged information. Both interventions keep all unmatched operations and use equality for ordinary seams. The independent check continues to evaluate ease against its original declaration.

* **Amount** replaces only the ratio where the prediction has already identified the correct gather pair and direction.
* **Declared** replaces the role, direction and ratio at every matched pair, treating a declared ordinary seam as equality. A wrong prediction at an unmatched address stays in the solve.

Both interventions use the supplied continuous ratio without grid rounding. The solver starts from the raw drawing for each changed set of operations and repeats the two projection stages. It uses the same 10 mm movement budget, cut checks and rematching as the original method. The point masses in the diagnostic record describe supplied ratios. The optimization counts passing operations. A failed first projection keeps the original median result and records a failure. A rejected second projection keeps the new first projection.

These substitutions use the same declarations as the evaluator. They measure sensitivity to the predictions on fixed pairs. They provide neither an inference method nor a bound on all possible corrections. In particular, neither can repair a missing segment or change a pairing. [Learning-based Seam Correspondence Reconstruction in Sewing Patterns, Section 4.3.5](https://arxiv.org/html/2607.21213v1) handles unequal segment counts by matching groups of seam segments and partitioning intervals. Here such changes would alter the grading addresses. Testing that alternative would require a separate correspondence protocol before decoding.

Run the diagnostic only with the development paths defined above.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/privileged_joint_gathers.py "$PAIR" "$REF" "${inputs[@]}" "$j/privileged" $flag
done
```

The [first eight cases](../reports/privileged_joint_8.csv) had 27 independent violations with the program head. The amount intervention changed 13 declarations on three designs and reduced violations to 21. The declared intervention changed 14 declarations on the same number of designs and also yielded 21 violations. No design verified in any arm. This small check is for the implementation.

### What accurate rules can change

Under the [full privileged intervention](../reports/privileged_joint_summary_500.csv), three outputs in each arm kept the first projection after a cut rejection. There were no first-stage failures or node-limit fallbacks. Four rejected generations remained in each denominator.

| Input to solver | Changed operations | Changed rule sets | Violations | T2 | Verified | Exact and verified |
|---|---:|---:|---:|---:|---:|---:|
| Predicted median | 0 | 0 | 1,454 | 100 | 60 | 40 |
| Matched amounts | 579 | 144 | 1,209 | 104 | 64 | 42 |
| Matched gather declarations | 948 | 211 | 1,024 | 105 | 66 | 43 |

The [amount substitutions](../reports/privileged_joint_seams_500.csv) recovered 245 of the 660 nonmodal gather errors and introduced two, leaving 417. Supplying all matched gather declarations left 325. Relative to prediction, 337 nonmodal errors were fixed and two introduced. The latter intervention also recovered 123 ordinary passes and lost 27. One additional modal gather failed. Changing one seam can alter adjacent seams.

The [paired totals](../reports/privileged_joint_contrasts_500.csv) give 0.490 fewer errors per input for amounts alone (95% design bootstrap interval 0.390 to 0.594) and 0.860 fewer with the matched gather declarations (0.716 to 1.018). The six additional verified designs in the latter arm came from five reference topologies. One previously passing T2 design failed while six gained T2. No previously verified design was lost.

Only 141 inputs had a complete original match. With the matched declarations, 66 of these passed all independent lengths and all 66 survived cutting, rematching and T2. Of the 434 inputs that did not verify, four failed generation, 355 had incomplete correspondence and 75 had complete matches but failed at least one length check. An incomplete reference match can reflect the generated structure or the assignment algorithm. On the 111 training-unseen designs, the error count fell from 436 to 380 with amounts and 320 with matched declarations. None of the five complete matches passed all length checks.

The next comparison should distinguish failed generation of seam structure from failure to assign corresponding edges. Improving conditional amount prediction has a separate, measurable target on matched nonmodal gathers. The results do not justify a new global threshold or a claim of better simulation.

To reproduce the stage counts, continue with the same private development directory.

```bash
python -B - "$j/privileged" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
root = Path(sys.argv[1])
manifest = json.loads((root / 'all/done.json').read_text())
rows = []
for name, expected in manifest["files"].items():
    content = (root / name).read_bytes()
    assert hashlib.sha256(content).hexdigest() == expected
    rows.append(json.loads(content))
for method in ("median_count", "amount", "declared"):
    for scope in ("all", "unseen"):
        group = [r[method] for r in rows if scope == "all" or r["unseen"]]
        keys = ("valid", "complete", "directed", "cut_directed", "stable_cut", "verified")
        print(method, scope, len(group), [sum(r[k] for r in group) for k in keys])
PY
```

## Separate GPU serialization pilot

The Qwen3-VL-4B-Instruct pilot used 128 training examples, 16 updates at global batch size eight and an 8,192-token generation budget. Four adapters operated on the same first eight validation images. All predictions entered the denominator. This pilot does not share the 500-image generator above.

| Output order | Supervision | Valid JSON | Compiled |
|---|---|---:|---:|
| Links first | [Geometry](../reports/edge_json_links_first_geometry_8.csv) | 0/8 | 0/8 |
| Links first | [Program](../reports/edge_json_links_first_program_8.csv) | 0/8 | 0/8 |
| Shapes first | [Geometry](../reports/edge_json_shapes_first_geometry_8.csv) | 3/8 | 0/8 |
| Shapes first | [Program](../reports/edge_json_shapes_first_program_8.csv) | 2/8 | 0/8 |

The three parseable geometry predictions had incomplete sewing plans. The two parseable program predictions had invalid seam opening codes. The other 27 outputs failed JSON parsing. All 32 failed the official compilation and scoring path. We cannot compare the effect of the solver on this pilot or infer the performance of longer training. Keep the original outputs in private storage.

The driver is [queue_edge_smoke.sh](../scripts/queue_edge_smoke.sh). With the sealed study root in `EDGE`, the original validation manifest in `INPUTS` and a private audit directory in `AUDIT`, repeat the output inspection without training or sampling.

```bash
for order in links_first shapes_first; do
  for arm in geometry program; do
    python -B scripts/audit_edge_json.py "$EDGE" "$INPUTS" "$order" "$arm" "$AUDIT/${order}_$arm"
  done
done
```
