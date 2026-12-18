# More correct panel graphs did not improve verification

The Program-guided planner recovered 14 additional panel graphs on balance. Only four of the 17 newly correct graphs reached complete seam matching. Across all 500 development images, the guided model verified 114 designs against 115 for Joint. We stop this intervention under the [exploratory protocol](single-draft-projection.md).

![Paired gains and losses in graph and garment metrics](../paper/single_draft.svg)

## Same drawing network and instruction reader

We selected Program guidance after observing the [structural ablations](local-draft-results.md). It uses the generated presence and location of sewing positions and the predicted pairings with flips. It discards the 8B adapter's coordinates and instructions. Each guided arm costs one extra 8B generation and uses the original training vocabulary of the Joint planner. An unusable draft provides no votes. Shift supplies a Program draft from the next image. All four methods use the same image-conditioned drawing network, Separate reader and guarded projection. Separate supports equality and gathering. It cannot declare ease. This limits what the joint endpoint can measure.

| Draft | Panel graph | Signed contour | Complete | T2 | Verified | Joint success | Panel IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 316 | 177 | 184 | 181 | 115 | 60 | .7410 | .7694 |
| Program | 330 | 195 | 183 | 181 | 114 | 58 | .7419 | .7686 |
| Geometry | 329 | 193 | 186 | 180 | 115 | 59 | .7411 | .7710 |
| Shift | 316 | 177 | 184 | 181 | 115 | 60 | .7411 | .7691 |

The four arms produced valid predictions on all 500 inputs. The three guided arms changed 98, 104 and 12 action sequences. We redrew 143 distinct new sequences, reusing exact duplicates within each input. Program increased panel graph recovery by 2.8 percentage points (paired 95% interval +1.2 to +4.6). Verification changed by −0.2 points (−1.2 to +0.8). The interval resampling the 325 target contour groups was −1.05 to +0.67. Geometry recovered nearly the same number of graphs and verified one more design than Program. Neither comparison establishes a benefit from the Program adapter's rule supervision.

Program repaired 50 seam failures in projection and introduced five, compared with 56 repairs and six new failures for the original Joint output. The count of designs failing the cutting test was 80 in both arms, with seven failures introduced and seven removed. Program satisfied its own instructions on 475 drawings and passed independent verification on only 114. All arms verified seven of the 111 unseen signed contours and none of the 42 novel panel graphs. No arm had a complete match in the latter group.

## Where the gains were lost

On the 17 transitions from incorrect to correct incidence, Program added four complete matches, two verifications and no joint successes. Losing correct incidence on three other designs cost no complete match. Among the 313 with correct incidence both times, 50 action sequences changed. There was one gain and six losses in complete matching, one gain and four losses in verification, and two losses without a gain in joint success. The extra correct graphs and the losses in verified garments thus arose on different designs.

## Why graph correctness was insufficient

A [retrospective audit](../reports/single_draft_gaps.csv) checked every newly correct graph, every newly incomplete match and every lost verification. These subsets overlap. On the 13 Program graph gains without a complete match, **all 13** required an increase in centered panel Chamfer cost to enforce the correct pattern of connections. The unrestricted minimum-cost panel assignment already conflicted with the graph. Among the six losses of complete matching there were four panel conflicts, one edge conflict and one tie within numerical tolerance. All four lost verifications satisfied the guided method's own program. Two lost their complete match. Among the two retaining full correspondence, one failed the reference residual test and T2 while passing the cutting test. The other failed the cutting test while passing T2 and the directed residual check. The Geometry control also had a panel conflict on all 11 newly correct graphs without a complete match.

We checked whether choosing different correspondences alone could address these cases. Among the 13 incomplete Program gains, 12 shared the signed sewing order with the reference. We tested all maps preserving cyclic order of sewn positions, partners and flips while ignoring free subdivisions. For each map, the independent reference specifies the intended type, donor and amount. Relaxing shared vertices allows every edge to use its own optimistic [length interval](../scripts/seam_reach.py), retaining the original 10 mm budget, pinned arcs and fixed handles. **Seven of the 12** still had some seam outside the 3 mm tolerance under every such map. Five escaped this necessary test. They may still fail the joint geometry problem. This bound concerns signed maps and the fixed solver variables only. It does not change the original evaluator.

We retain the original planner and discontinue the extra draft at this stage. A future drawing experiment should test whether panel dimensions and stitch lengths can stay compatible with predicted topology before local projection. [SewFusion's Panel-Forcing](https://arxiv.org/html/2609.23548v1) exposes a geometry model to predicted topology while training against target geometry. To adapt this idea here, the correspondence of predicted panels and sewing positions to the training labels must be established explicitly. Treating an unmatched generated edge as a reference equality could introduce false supervision.

## Reproduction

Use the [development directories](redraw-replay.md), the Joint and 8B prediction archives, and the [local guidance study](local-draft-results.md). For each of the first three commands, run with `--first` and then without the flag before starting the next command. Run the plot command once after checking the public tables. To check the stored grades and all four public tables, rerun the grading command with `--published`. The retrospective audit also supports `--published`. See the [dated log](../reports/daily/2026-12-18.md) for pilot and full receipts.

```bash
nice -n19 "$py" -B scripts/single_draft_projection.py "${d[@]}" "${heads[@]}" "$star" "$val"
nice -n19 "$py" -B scripts/grade_single_draft.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/single_draft_gaps.py "$star" "$paired" "$refs"
"$py" -B scripts/plot_single_draft.py
```

[Scores](../reports/single_draft_scores.csv) · [Paired differences](../reports/single_draft_pairs.csv) · [Incidence transitions](../reports/single_draft_changes.csv) · [Decision](../reports/single_draft_gate.csv)
