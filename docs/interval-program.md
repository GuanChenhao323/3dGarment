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
# EaseRun is the earlier add_ease_instructions archive, including the Separate lookup.
run_both scripts/compare_interval_instructions.py "$PAIR" "$REF" "$G/draw" "$F/draw" "$U/blind" "$U/grade" "$I/draw" "$EaseRun/blind" "$I/attach"
cmp reports/interval_instructions.csv "$I/attach/all/rules.csv"
cmp reports/interval_instruction_contrasts.csv "$I/attach/all/contrasts.csv"
```
