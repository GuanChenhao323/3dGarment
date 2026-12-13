# Directed seam intervals at a fixed generated drawing

The [closure experiment](closure-cross.md) found predicted gathers on reference ease seams. [Adding ease after selecting gathers](ease-completion.md) leaves those decisions unchanged. We test whether predicting the allowed material range at each generated address helps distinguish the two operations. This is a development experiment. We reuse the 500 images and one frozen image generator. The formal test remains sealed.

## Representation and learning objective

Let u be the fraction of material taken up on the donor edge. A gather of ratio r requires u = 1 − 1/r. Ease of cap c permits any fraction from zero through c/(1+c). Assign opposite signs to the two donor choices. A plain seam yields the interval [0,0]. A gather yields a point [u,u] or [−u,−u]. An ease request yields [0,u] or [−u,0]. Reversing the edge order negates and exchanges the endpoints. The operation and direction are stored explicitly, so a zero cap remains distinguishable from a plain seam.

Each direction gets the same two-edge network with the two input orders exchanged. The classifier has one plain logit averaged over the orders, two ease logits and two gather logits. Each direction also predicts the conditional amount on 33 equally spaced points from 0 to 1/11 for ease, and 129 from 1/11 to 2/3 for gathers. The bounds cover the procedural training labels. Geometrically inferred ratios over three are clipped. Training target mass is linearly interpolated onto adjacent points.

[Training](../scripts/train_interval_program.py) combines role cross-entropy and conditional amount cross-entropy on the target donor, with no amount loss for plain seams. The additional term compares predicted and target marginal distributions for each ordered endpoint, averaging the integrated squared CDF errors over the two endpoints. To see how this works, consider positive donor fractions x below 1/11. The probability that the lower endpoint exceeds x equals the probability of a positive gather. For the upper endpoint, add the probability of positive ease times its conditional tail above x. At and above 1/11 both endpoints use the positive gather tail. Reflection gives the other half of the integral. This is exact for the discretized laws. An ease and a gather at the shared boundary have identical outer limits and different inner limits. Their deterministic endpoint loss is 1/22. The role loss remains necessary for coincident intervals.

| Fit | Label source | Weight on endpoint loss |
|---|---|---:|
| Categorical | Program | 0 |
| Interval | Program | 5 |
| Measured | Estimated from training lengths | 5 |

All three fits use the same frozen features, architecture, initialization, training images, batches and 18 epochs. Interval versus Categorical isolates the loss. Interval versus Measured isolates the source of supervision within this architecture. EE uses equality and ES the earlier gather predictor. These last two are system comparisons with different training budgets. None of the new heads changes the original decoder or trains jointly with it.

## Inference and evaluation

The [prediction code](../scripts/draw_interval_program.py) reads the image embedding and the model's own generated actions. For each generated stitch it chooses the most probable role and the conditional median for that role's donor. It serializes a local edge pointer and an executable cap or ratio. All interventions start from the identical equality closure and use one 10 mm L1 projection. This controls the motion budget but may suppress fullness before projection.

The [grader](../scripts/grade_interval_program.py) checks initial correspondence against the archived E start, then independently rematches projected geometry. All 500 designs, including rejected generations, remain in design-level counts. Joint success requires [correct instructions](rule-recovery.md) for every reference stitch and verified geometry. T2 retains the equality default for unmatched outputs. We distinguish a correct amount on the target receiver from a projected residual within 3 mm with the correct donor. These two local tests use the same E addresses, which differ from the Prior anchors. Paired contrasts resample designs and are exploratory.

## What changes after executing the instructions?

The [independent scores](../reports/interval_execution.csv) include 15 rejections in every arm. All 485 returned projections could be evaluated, and the initial reference map completely matched 183 designs. The two local columns count the correct donor and a residual within 3 mm on the projected drawing.

| Policy | T2 | Verified | Joint | Joint and exact graph | Frequent / 119 | Other / 917 | Mean IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EE | 242 | 92 | 36 | 28 | 0 | 0 | .688468 | .713441 |
| ES | 179 | 110 | 53 | 46 | 107 | 42 | .693706 | .709004 |
| Categorical | 172 | 109 | 85 | 63 | 105 | 52 | .693703 | .709168 |
| Interval | 172 | 109 | 84 | 62 | 106 | 49 | .693766 | .707987 |
| Measured | 161 | 104 | 49 | 38 | 114 | 43 | .694087 | .707474 |

At identical program supervision, adding the endpoint loss gains one geometry verification and loses one. It loses one joint success and gains none. Both models pass T2 on 172 designs, with two changes each way. At identical endpoint loss, program labels gain 35 joint successes, five geometry verifications and 11 T2 passes over measured labels, without losses on those metrics. The [paired differences](../reports/interval_execution_contrasts.csv) condition on one fit. With only five discordant geometry verifications, the two-sided sign test for that comparison gives p = .0625.

Interval improves verification over EE by 17 designs but loses 70 T2 passes on net. On the 111 unseen targets all methods verify four designs. Interval and Categorical each attain four joint successes, only one with the exact contour graph. Improving the instruction reader alone leaves the upstream correspondence limit in place. We retain the categorical and lookup baselines and do not promote the endpoint loss.

## Additional control with solved geometry held fixed

We registered the three new fits before training. After the eight-design pilot, we added a [fixed-geometry comparison](../scripts/compare_interval_instructions.py) to measure whether these fits recover better instructions than an existing [allowance lookup](ease-completion.md). This control retains the solved ES coordinates and the E reference mapping on every image. Lookup attaches ease to some plain outputs of Separate. It never changes its gathers. No policy gets a second solve. The attached instructions are assessed against target declarations even when the fixed drawing fails to implement them.

Full rule recovery requires the correct role, side and amount on all seams with complete matching. Joint additionally requires ES verification. Fixed joint further checks that the ES drawing implements the attached instructions on all generated stitches within the directed 3 mm tolerance. We also check each learned predictor's own solved drawing against its own instructions. For ES and Lookup this last drawing is always ES. Such agreement alone gives no evidence of agreement with the target.

### Results with fixed ES coordinates

The [counts](../reports/interval_instructions.csv) use the 9,032 E matches in 500 images. The last column counts predictions that ask for a gather at an unmatched address, where the reference cannot establish an intended role.

| Instructions | Correct / 9,032 | Ease hits / 648 | Other-ratio hits / 917 | All instructions | Joint | Joint and exact graph | Unmatched gathers |
|---|---:|---:|---:|---:|---:|---:|---:|
| ES | 7,534 | 0 | 135 | 54 | 53 | 46 | 1,182 |
| Lookup | 7,821 | 329 | 135 | 87 | 85 | 64 | 1,182 |
| Categorical | 7,855 | 384 | 131 | 87 | 84 | 62 | 1,281 |
| Interval | 7,835 | 375 | 124 | 85 | 84 | 62 | 1,302 |
| Measured | 7,300 | 369 | 122 | 49 | 49 | 38 | 1,305 |

The [paired comparisons](../reports/interval_instruction_contrasts.csv) separate the training label from the loss. At the same loss, program labels gain 35 joint successes and lose none compared with measured labels, or 7.0 percentage points (95% paired bootstrap interval 4.8 to 9.2). Of 535 additional correct instructions, 526 are plain seams, six are ease and three are gathers. Measured predicts 1,407 ease instructions versus 799 for Interval. The advantage mainly comes from conserving plain seams. The four Interval successes on 111 unseen graphs include only one exact graph.

The [training audit](../reports/gather_threshold_train_10000.csv) locates one source of disagreement. Of 223,993 program plain seams, the length heuristic labels 203,082 plain and 2,847 gather, leaving 18,064 labeled ease. The heuristic supplies 39,683 ease labels overall versus 22,573 in the program. The source comparison therefore changes both prevalence and per-address decisions.

At the same label source, adding the endpoint loss leaves the joint success set unchanged and reduces correct instructions by 20. Ease-to-gather errors are 110 for Interval, 109 for Categorical and 91 for ES and Lookup. The proposed loss fails to separate these two operations more reliably. Against Lookup, Interval gains one joint design and loses two. Its 46 extra correct ease instructions coincide with 21 fewer correct plain instructions and 11 fewer correct gathers. We have no basis for replacing the lookup on this evidence.

Each joint success also satisfies every attached instruction within 3 mm on ES. Across all 500 designs only 184 satisfy all attached Interval instructions on that geometry. Letting the interval head project its own instructions raises this self-consistency count to 192. Self-consistency does not check the reference. Independent scoring after projection is a separate experiment.

## Does the training histogram explain the source difference?

After inspecting the fixed-geometry comparison we [fit a histogram control](../scripts/train_prevalence_control.py). It gets the program's three training totals and no program label at an individual seam for this fit. Backbone, features and endpoint loss remain unchanged. Sort measured nonzero absolute log ratios from largest to smallest in the original training order. Assign 55,096 gathers and then 22,573 ease seams, leaving 223,993 plain seams. Read donor and amount from the measured lengths. This control receives aggregate program information.

In the full training set the cutoffs correspond to 10.368% excess for gather and 4.823% for ease. At the lower cutoff 41 of 135 tied cases receive ease. We clip 1,435 inferred allowances to 10% and 24 inferred gather ratios to three. Comparison to Measured changes both the frequency and assigned targets through this deterministic procedure. It cannot isolate a change of prior probability alone. The [blind predictor](../scripts/read_prevalence_control.py) and [fixed-coordinate grader](../scripts/grade_prevalence_control.py) use the original ES comparison, with no fit on validation labels.

The [three-count fit](../reports/interval_prevalence.csv) reaches 48 joint successes compared with 49 using measured labels. Correct plain instructions increase from 6,692 to 7,004, while hits on the 119 matched 1.1× gathers fall from 117 to two. The estimated lower threshold for gathering exceeds 1.1. This discontinuity complicates interpretation of the [paired differences](../reports/interval_prevalence_contrasts.csv).

We therefore added a second [training control](../scripts/train_ease_count.py) after seeing this loss. Keep all 56,552 measured gather labels with their original direction and value. Among measured ease labels, retain the 22,573 largest measured ratios and set the rest to plain. The lower boundary is 4.545% excess, taking 38 of 72 ties in original order. This leaves 222,537 plain seams. Both count controls use the same model, loss, order, features and evaluation. The count row in each table refers to that table's adjustment.

The [ease-count adjustment](../reports/interval_ease_count.csv) retains 117 of 119 frequent-ratio hits and reaches 60 joint successes. Relative to this stronger control, Interval [gains 27 designs and loses three](../reports/interval_ease_count_contrasts.csv). Interval recovers 223 more plain requests, 50 more ease requests and one more frequent-ratio gather. It recovers one fewer gather at other ratios, giving a net gain of 273 correct instructions.

![Four training conditions with identical generated geometry](../paper/interval_control.svg)

We [bootstrap entire target graphs](../scripts/cluster_interval_controls.py) with replacement, keeping each group's designs together, and repeat after collapsing consecutive free edges. Each of 10,000 draws reselects the best of Measured, the three-count control and the ease-count control separately for each metric. We divide by the number of sampled designs. These [intervals](../reports/interval_clusters.csv) account for repetition within groups and selection among these three comparisons. They condition on one fit per arm and the exploratory development protocol.

| Grouping | Groups | Net-positive / negative groups vs ease count | Minimum gap after dropping any one group | Joint difference, 95% interval (pp) |
|---|---:|---:|---:|---:|
| Exact contour graph | 325 | 18 / 1 | 20 designs | 4.8 [2.33, 7.68] |
| Merged free edges | 267 | 13 / 0 | 18 designs | 4.8 [1.96, 8.46] |

With exact graph recovery also required, joint success is 62 versus 46. On exact graph resampling the interval for added correct plain instructions is 0.30 to 0.56 per design. For ease it is −0.017 to 0.043 and for nonmodal gathers −0.056 to 0.016. The data support better whole-program recovery at fixed geometry and fewer plain errors. They do not establish superior continuous amount estimation.

## Reproduction

Continue from [closure replay](closure-cross.md#replay) and use the five frozen input paths in the args array from [signed feed](signed-feed.md#reproduction). Choose a new directory I in the server home. The commands use one CPU thread. Only the grader receives evaluation references.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${py[@]}" scripts/train_interval_program.py "${args[@]}" "$I/pilot" --small
"${py[@]}" scripts/train_interval_program.py "${args[@]}" "$I/full"
for stage in pilot full; do
  flags=()
  if test "$stage" = pilot; then flags+=(--first); fi
  "${py[@]}" scripts/draw_interval_program.py "${args[@]}" "$I/full" "$P" "$G/draw" "$F/draw" "$U/blind" "$I/draw" "${flags[@]}"
  "${py[@]}" scripts/grade_interval_program.py "$PAIR" "$REF" "$G/draw" "$F/draw" "$U/blind" "$U/grade" "$I/draw" "$I/grade" "${flags[@]}"
done
cmp reports/interval_execution.csv "$I/grade/all/scores.csv"
cmp reports/interval_execution_contrasts.csv "$I/grade/all/contrasts.csv"
# EaseRun is the earlier add_ease_instructions archive, including the Separate lookup.
run_both scripts/compare_interval_instructions.py "$PAIR" "$REF" "$G/draw" "$F/draw" "$U/blind" "$U/grade" "$I/draw" "$EaseRun/blind" "$I/attach"
cmp reports/interval_instructions.csv "$I/attach/all/rules.csv"
cmp reports/interval_instruction_contrasts.csv "$I/attach/all/contrasts.csv"
"${py[@]}" scripts/train_prevalence_control.py "${args[@]}" "$I/count_pilot" --small
"${py[@]}" scripts/train_prevalence_control.py "${args[@]}" "$I/count_fit"
run_both scripts/read_prevalence_control.py "${args[@]}" "$I/count_fit" "$P" "$I/draw" "$I/count_draw"
run_both scripts/grade_prevalence_control.py "$PAIR" "$REF" "$G/draw" "$U/blind" "$U/grade" "$I/attach" "$I/count_draw" "$I/count_grade"
cmp reports/interval_prevalence.csv "$I/count_grade/all/rules.csv"
cmp reports/interval_prevalence_contrasts.csv "$I/count_grade/all/contrasts.csv"
"${py[@]}" scripts/train_ease_count.py "${args[@]}" "$I/ease_pilot" --small
"${py[@]}" scripts/train_ease_count.py "${args[@]}" "$I/ease_fit"
run_both scripts/evaluate_ease_count.py predict "${args[@]}" "$I/ease_fit" "$P" "$I/draw" "$I/ease_draw"
run_both scripts/evaluate_ease_count.py grade "$PAIR" "$REF" "$G/draw" "$U/blind" "$U/grade" "$I/attach" "$I/ease_draw" "$I/ease_grade"
cmp reports/interval_ease_count.csv "$I/ease_grade/all/rules.csv"
cmp reports/interval_ease_count_contrasts.csv "$I/ease_grade/all/contrasts.csv"
run_both scripts/cluster_interval_controls.py "$PAIR" "$REF" "$I/count_grade" "$I/ease_grade" "$I/clusters"
cmp reports/interval_clusters.csv "$I/clusters/all/control.csv"
python -B scripts/plot_interval_control.py
```
