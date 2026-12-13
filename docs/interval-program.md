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
```
