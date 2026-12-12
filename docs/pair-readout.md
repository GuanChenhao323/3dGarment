# Learning directed stitch operations on a frozen image generator

The [plain serial model](vertex-reachability.md) learned to generate anonymous panels, curves and paired edges from images. It received no relation targets during training. Freeze its weights and train a small head that predicts one executable operation for each predicted stitch. All heads use the same underlying image and action features. Validation replays the archived free predictions, including four length-limit failures. Training uses teacher-forced actions, so the head can still face a train–test gap in edge states and stitch pairing.

## Model

Read the 96-dimensional fused representation at both referenced edges. Recover the opening and closing actions from the compiled stitch addresses and verify both lookups. For each pair of states $a,b$, evaluate the same 192 → 64 → 5 network with a SiLU activation on both concatenations $[a,b]$ and $[b,a]$. Average the equality logits. Each order supplies two more class logits (ease and gather) and their log amounts. Swapping **fixed** states swaps both directed choices while preserving equality. Regenerating a sequence in another order can change the states.

Train each of the 12,677-parameter heads with AdamW, learning rate 0.003, weight decay 0.01, gradient norm cap 1 and seed 1212. Replay the archived batch order for 18 epochs on 10,000 training designs with 301,662 stitches. The loss is 0.4 times five-way cross entropy plus a smooth L1 penalty with transition 0.05 on the selected log amount. Equality contributes zero regression loss. Average over all stitches in the batch.

* **program** uses program declarations in the loss.
* **measured** uses labels derived from the training curves.
* **opener** uses declarations and zeros the closing state. The retained state still has contextual information.

Equality, a second frozen program network applied to the plain predictions (cross), and matched reference declarations (declared) provide controls. Only the last receives privileged information at inference. Type and direction scores count matches at the original addresses without checking the amount. Solver evaluation checks actual length residuals against independent reference operations. The full rematch pass also measures changed correspondences, fidelity and T2.

## Reproduction

Prepare the [anonymous study](anonymous-pattern-study.md), the plain control and the [shared-length evaluation](shared-lengths.md) first. Keep features, checkpoints and per-design traces in the server home directory. Use the same single-thread CPU environment as the parent study.

```bash
for part in pilot full; do
  d="$OUT/anonymous/$part"
  r="$d/readout"
  python -B scripts/train_pair_readout.py "$FEATURES" "$d/data" "$d/fit" "$d/plain" "$r/fit"
  python -B scripts/predict_pair_readout.py "$FEATURES" "$d/data" "$d/fit" "$d/plain" "$d/plain_pred" "$r/fit" "$r/pred"
done
for flag in --first ""; do
  for mode in "" --full; do
    python -B scripts/score_pair_readout.py "$PAIR" "$REF" "$d/pred" "$d/score" "$d/plain_pred" "$d/plain_score" "$d/shared_length/plain" "$r/pred" "$r/score" $flag $mode
  done
done
```

The [prediction counts](../reports/pair_readout_predictions_500.csv) cover 13,498 generated stitches on 496 valid designs in each arm. Counts alone do not measure correctness. Compare all 500 inputs, retaining rejected outputs as failures. This is a development experiment.

## What changed when we changed the relation?

The [fixed-direction results](../reports/pair_readout_verified_summary_500.csv) compare all arms on the same generated geometry. Of 1,451 matched non-equal seams, the opener got 876 classes and directions correct, the two-edge program head 1,057. Both verified 43 designs. The [switch analysis](../reports/pair_readout_switches_500.csv) considers only the 14 cases where program and equality disagreed on verification. Each intervention replaces complete reference operations on one disjoint error class. A type correction therefore supplies the associated direction and amount as well. Amount corrections apply only to cases with the right type and direction. Error causes are counted by seam and intervention successes by design.

The nested policy preserves predicted gathers. Solve a second problem in which each predicted ease becomes equality. If every tightened relation has residual at most 3 mm and there are no cut failures, select this candidate. Otherwise retain the original prediction-based solution. Cache the equality control when the tightened drawing contains no gathers. Keep the original codes intact. Compare with always tightening and with the original projection on the same predictions. This policy was designed after examining the development cases.

The [free-boundary run](../reports/free_pair_verified_summary_500.csv) is separate. It keeps the learned relation types and lets unstitched straight edges turn. It tightens the non-equal residual target to zero, preserving the 3 mm acceptance criterion. The margin control uses 2.99 mm. This experiment uses the plain generator only.

## Run the additional controls

Complete the fixed-direction comparisons first. Use the development paths from the parent study. Neither the original validation data nor model outputs should be written to the code checkout.

```bash
d="$OUT/anonymous/full"
r="$d/readout"
s="$d/shared_length"
base=("$PAIR" "$REF" "$d/pred" "$d/score")
readout=("$d/plain_pred" "$d/plain_score" "$r/pred" "$r/score")
python -B scripts/audit_pair_switches.py "${base[@]}" "${readout[@]}" "$r/switch"
for flag in --first ""; do
  for mode in "" --full; do
    python -B scripts/free_pair_readout.py "${base[@]}" "${readout[@]}" "$r/free" $flag $mode
  done
  args=("${base[@]}" "$s/solve" "$s/check" "${readout[@]}" "$r/nested")
  python -B scripts/nested_ease.py "${args[@]}" $flag
  for stage in "" --merge; do
    python -B scripts/rematch_nested_ease.py "${args[@]}" "$s/rematch" "$s/paired" "$r/replay" $flag $stage
  done
  python -B scripts/given_graph_radius.py "$PAIR" "$FEATURES" "$d/data" "$d/fit" "$d/plain" "$r/given" $flag
done
```

The last command is a privileged diagnostic. It uses the correct anonymous action sequence including connectivity, flip and endpoint order. Each network still draws every vertex, curve type and placement using the image and the given graph. Reference operation codes enter after drawing, with correspondence supplied by the reference addresses. We measure the smallest whole-curve displacement satisfying all reference operations simultaneously within each linear program. The radius is conditional on the allowed deformations. A feasible minimum need not pass cutting checks, and a failed check on one minimizer does not rule out another minimizer. The vertex error averages Euclidean distance at known indices within each drawing, then averages over valid drawings. It is reported in micrometres.

## Source geometry control

Run the [same-address comparison](../reports/given_graph_barriers_500.csv) after both given-graph runs.

```bash
for flag in --first ""; do
  python -B scripts/given_graph_barriers.py "$PAIR" "$r/given" "$r/barriers" $flag
done
```

The reference rows check the source coordinates with exactly the same declarations. The column `blocked` counts seams that cannot pass even when each edge is allowed its own interval of attainable lengths under the 10 mm movement bound. The column `new_blocked` restricts these to seams whose source coordinates already met the declaration. The column `isolated` counts drawings without any such isolated obstruction, and `coupled` counts those that nevertheless fail the joint problem. This relaxation can overestimate attainable lengths. All comparisons preserve source edge indices, so a poor IoU match cannot itself cause these failures.

## Bounded comparison with a common policy for ease

Use the same variables as the free-boundary run. Both training targets now share one interpretation of predicted ease. Project it as equality and retain directed gathers. The solver targets a residual of 2.99 mm for equality and zero for gathers. Reference evaluation always uses 3 mm. A 10 mm L1 limit holds on each curve via diagonal support bounds, with both endpoints checked on straight edges. Only unstitched straight edges can rotate. Outputs with new cutting defects are disallowed. The solve step records a pointer to the original equality output for predictions without gathers, or to the corresponding unmodified head for predictions without ease. Other cases are recomputed in the original sorted constraint order. The scoring step resolves those pointers against the sealed archive.

```bash
for flag in --first ""; do
  python -B scripts/bounded_gathers.py "$d/plain_pred" "$r/pred" "$r/bounded" $flag
  for mode in "" --full; do
    python -B scripts/score_bounded_gathers.py "${base[@]}" "${readout[@]}" "$r/free" "$r/bounded" "$r/bounded_score" $flag $mode
  done
done
python -B scripts/audit_bounded_gathers.py "${base[@]}" "$d/plain_pred" "$d/plain_score" "$r/free" "$r/bounded" "$r/bounded_score" "$r/audit"
```

The [full results](../reports/bounded_gather_full_summary_500.csv) use prior for the original program predictor and anchor for the original measured predictor, both with ease intervals. The [paired contrasts](../reports/bounded_gather_full_contrasts_500.csv) use 10,000 design-level resamples and a two-sided sign test ignoring ties. Counts refer to all 500 images. Divide scaled IoU, F1, paired means, bounds and probabilities by one million. Chamfer is averaged over valid drawings only.

[Disagreement categories](../reports/bounded_gather_mechanism_500.csv) are assigned before grading. Differences in the set of gathered seams take priority over direction differences, followed by ratios. [Replay](../reports/bounded_gather_events_500.csv) inspects discordant cases and counts failing reference operations on the losing drawing. [Topology sensitivity](../reports/bounded_gather_clusters_500.csv) groups designs by exact reference contour isomorphism. Let each topology contribute its net number of wins. Enumerate the distribution of the sum under independent sign flips of these contributions by discrete convolution. The reported probability includes absolute sums at least as large as observed. This sensitivity assumes sign symmetry across independent topology groups. It does not correct selection on the development set.

## Does a predicted gather need its own ratio?

All 15 additional verified designs in the original program versus equality comparison used two reference gathers with ratio 1.10. We therefore chose a constant-ratio diagnostic after inspecting development results. We verified that 1.10 is also the unique mode among training gathers after rounding to five decimals (2,818 of 55,096). This constant uses program supervision even in the measured-head diagnostic. Each head still predicts where to gather and in which direction. Both controls reuse the bounded geometry policy, projecting every other seam as equality. The control cannot establish how well an unlabelled system would perform.

Run after the bounded comparison, keeping the full-model directories above. The solver receives training labels, predicted drawings and predicted rules. It never receives development references. The scorer checks archived input digests, independently replays the original residuals and compares corrected drawings on the same initial reference matches. The second pass recomputes correspondence on every drawing, including those that fail the first checks.

```bash
m="$r/modal"
for flag in --first ""; do
  python -B scripts/solve_modal_gather.py "$d/data" "$d/plain_pred" "$r/pred" "$m/pred" $flag
done
for flag in --first ""; do
  for mode in "" --full; do
    python -B scripts/score_modal_gather.py "$PAIR" "$REF" "$d/plain_pred" "$d/plain_score" "$r/free" "$r/bounded" "$r/bounded_score" "$m/pred" "$m/score" $flag $mode
  done
done
```

The [verification counts](../reports/modal_gather_verified_summary_500.csv) include all 500 designs. The [paired comparisons](../reports/modal_gather_verified_contrasts_500.csv) count designs gained and lost. Keeping the program head's predicted locations and directions but setting every ratio to 1.10 verified 60 designs. The learned ratios verified 58, with zero gains and two losses relative to the constant. The measured head verified 59 with the constant and 54 with learned ratios. Equality verified 43.

The [seam comparison](../reports/modal_gather_seams_500.csv) partitions 8,187 matched reference operations. A fix changes a residual above 3 mm to one within tolerance, and harm is the reverse. Each design contributes its number of fixes minus harms in each group, including zeros. Divide ppm values by one million for the mean change in passing seams per design and its 95% paired bootstrap interval over designs. This comparison omits unmatched seams. Groups can overlap at the design level.

| Reference group | Matched | Over tolerance with constant, program head | Over tolerance with learned ratio | Fixed | Harmed |
|---|---:|---:|---:|---:|---:|
| Gather at 1.10 | 112 | 10 | 23 | 0 | 13 |
| Other gathers | 760 | 712 | 670 | 65 | 23 |
| Other operations | 7,315 | 1,199 | 1,195 | 168 | 164 |

The learned program ratios yield 0.084 more passing nonmodal gathers per design (interval 0.042 to 0.128). They lose 0.026 passing modal gathers per design (interval −0.040 to −0.014). These intervals describe a repeatedly inspected development set. They do not account for selection or clustering by topology. The high failure rate on nonmodal gathers limits the whole-design result.

### Bounds on matched gather lengths

```bash
for part in first all; do
  flag=""
  if [ "$part" = first ]; then flag=--first; fi
  python -B scripts/audit_modal_barriers.py "$d/plain_pred" "$r/pred" "$d/plain_score" "$r/free" "$m/pred" "$m/score" "$m/barriers/$part" $flag
done
```

The [ordered partition](../reports/modal_gather_barriers_500.csv) tests geometry before inspecting predicted roles. For a reference gather with ratio r and two independent length intervals [a, A] and [b, B], even the most favorable residual is at least max(0, a/r − B, b − A/r). We flag an obstruction if this exceeds 3.000001 mm. The first relaxation (`mobile`) allows rotation of the chord and ignores interior motion while preserving curve shape up to a similarity. The second (`blocked`) adds only the extra obstructions due to fixed sewn directions, curve support and scale restrictions. The categories are disjoint. The remaining rows describe missed gathers, reversed directions and correct directed gather locations. The last category ignores magnitude. Passing the interval test does not guarantee joint feasibility or a clean cut.

On 760 nonmodal matched gathers, 220 fail the first bound and 21 more fail the second. Among the remaining 519, the program head misses 124, reverses 7 and chooses the correct direction for 388. The respective failure counts after projection are 111, 7 and 311. Of 42 net gains over constant magnitude, 40 occur in the correctly directed group. Two net gains on missed gathers can arise from moving other edges of the same drawing. We should next substitute independent reference magnitudes only at correctly directed addresses while keeping the same drawing and predicted incidence. This would test how much residual error survives even with privileged magnitudes.

### Full rematch

The [full summaries](../reports/modal_gather_full_summary_500.csv) reproduce the verification counts. Program predictions with learned and constant magnitudes yielded 97 and 98 T2 passes, respectively. The [paired difference](../reports/modal_gather_full_contrasts_500.csv) was one gain and two losses. Learned magnitudes increased mean panel IoU by 0.002228 (design bootstrap interval 0.001100 to 0.003371). The stitch F1 difference was 0.004363 (−0.001031 to 0.009908). The data support a small contour difference on this development set. The F1 interval includes zero.
