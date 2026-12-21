# What changes when free edges move?

**Predicting two panel layouts together recovered six discrete contours that independent decisions missed on the same images. All six target contours had appeared in training.** A control restricted to the same combinations as the joint predictor recovered 186 of 500 contours. Joint recovered 191. These development comparisons use generated panel graphs, stitch partners and instructions. They do not test the reserved E1 hypothesis.

![Paired decisions and the separate reference-assisted reachability experiment](../paper/free_positions.svg)

## Hold the stitches fixed and move their addresses

Start with the [cyclic decoder on Coupled graphs](sewn-neighbors-results.md). Each panel has an ordered list of sewn positions. Moving free edges changes the positions' absolute addresses. For instance, the masks 10110 and 1101 each have three sewn positions. The same stitch can refer to the second one in both, at indices 2 and 1 respectively. We recompile both ends by rank, preserving orientation, operation, donor and value. This permits entire free runs to disappear or open. The first comparison uses mask frequencies from 10,000 training designs. All 500 image inputs remain in the denominator.

| [Layout](free-positions.md) | Changed | Exact contour | Exact with all commands | Exact on 111 unseen contours | Exact on 42 unseen graphs |
|---|---:|---:|---:|---:|---:|
| Source | 0 | 170 | 71 | 5 | 3 |
| Degree | 362 | 77 | 45 | 1 | 0 |
| Partners | 173 | 182 | 78 | 7 | 3 |
| Roles | 176 | 181 | 77 | 7 | 3 |
| Shuffled | 181 | 179 | 77 | 6 | 3 |
| Visual | 137 | 182 | 74 | 6 | 3 |

The complete contour score checks cyclic edge succession, subdivisions, sewing partners and flips. It ignores coordinates and panel names. The next column additionally requires a single correspondence matching all operations, donor directions and numerical values at 3 mm tolerance. Without checking the free positions all methods recover the same 309 signed orders and 113 complete programs. Roles changes 331 panels in 176 designs, opening or closing entire runs in 98. Against Source it gains 26 exact contours and loses 15 (+2.2 percentage points, 95% interval −0.62 to +5.11). It loses one to Partners and has only two net gains over shuffled roles. The [role test](../reports/position_gate.csv) fails. We use Partners for the next discrete comparison and retain Source and Roles for the [prespecified drawings](free-position-drawings.md). [Scores](../reports/position_scores.csv) · [Changes](../reports/position_pairs.csv)

## How much can a perfect selector change?

The [reference-assisted diagnostic](free-position-support.md) minimizes panel replacements under a cyclic match. Choosing independently among six generated options per panel can recover 201 contours. Choosing from the training dictionary can recover 295, with 27 additional single-panel and 87 additional multi-panel changes relative to Roles. Removing all restrictions yields 309. Requiring all commands under that same match gives 79, 112 and 113 respectively, versus 77 for Roles. These are existence tests. They do not supply a way to choose at inference.

Among the original 89 plans containing a locally unseen mask or stitch combination, Roles recovers 18 contours. All 18 now use combinations known at those named locations. Of the 24 still using new options, none recover the contour. This local test does not identify a whole garment as a known template. On 42 unfamiliar panel graphs the frozen generator gets six graphs right, then five signed orders and zero full programs. Arbitrary free edges cannot recover the other 37 orders. [Feasibility](../reports/position_support.csv) · [Local novelty](../reports/position_novelty.csv)

## Joint prediction on identical training examples

The [paired experiment](paired-positions.md) identifies 270 strata with enough observations and dependence between two panels' masks. A greedy disjoint matching selects 596 pairs on 334 designs. Unpaired panels retain Partners. Each pair uses a common vector of linear ridge weights conditioned on the current image. Separate sums the weights for each panel's mask independently. Joint sums them for the complete pair. These are regression scores and may be negative. Prior uses only the pair frequency. Shift changes only the image used to weight the paired decisions.

| Method | Changed vs Partners | Exact | Exact with all commands |
|---|---:|---:|---:|
| Partners | 0 | 182 | 78 |
| Prior | 5 | 182 | 78 |
| Shift | 90 | 174 | 75 |
| Separate | 80 | 185 | 79 |
| Restricted, follow-up | 73 | 186 | 80 |
| Joint | 65 | 191 | 82 |

Joint and Separate differ on 36 designs. Joint gains six exact contours and loses none (+1.2 points, +0.38 to +2.26). It gains three common successes without a loss. Relative to Partners it gains 17 and loses eight (+1.8 points, −1.22 to +5.37). Against Shift it gains 28 and loses 11. The [decision rule](../reports/paired_position_gate.csv) advances Joint for a geometry check. Both visual methods recover seven contours on the 111 unseen targets and three on the 42 unseen graphs. Neither recovers all instructions with an exact contour on either subset. The intervals throughout resample signed contour groups 10,000 times, with 325 groups overall. Repeated use of this development cohort makes these intervals descriptive. [Scores](../reports/paired_position_scores.csv) · [Paired differences](../reports/paired_position_pairs.csv)

For 21 designs Separate chose a combination absent from the corresponding training stratum. We therefore added a [support-matched control](restrict-positions.md) maximizing the sum of the marginal scores over observed pairs. It gains two and loses one against Separate. Joint still gains five without a loss against this control (+1.0 points, +0.20 to +1.99). Three gains come from the 21 designs and two from the other 479. The simpler restriction accounts for one net contour. Joint scoring adds information about which of the observed combinations to choose. [Control](../reports/restricted_positions.csv)

## From discrete boundaries to verified drawings

The [first drawing study](free-position-drawings.md) required 676 different drawings and the [paired follow-up](paired-drawings.md) added 97. Every comparison retains all 500 inputs. No generation rejection, missing relation or solver failure occurred in these runs. A valid output still has to pass the checks below. We projected the same raw vertices under equality, the training mode or predicted instructions, allowing at most 10 mm L1 movement per vertex. This limit applies within a drawing. Changing the layout can change the entire initial drawing. Mode and predicted instructions differ on 301 designs.

Verification requires the T2 check, complete correspondence, passing cut and directed reference checks and a stable match after rematching. The last success measure additionally requires correctly recovering and satisfying the full program. IoU and stitch F1 are averages over all 500 images.

| Layout | Requested operation | T2 | Verified | Verified with full program | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|
| Source | Predicted | 101 | 69 | 65 | .735813 | .755657 |
| Roles | Predicted | 117 | 78 | 75 | .742083 | .761278 |
| Partners | Predicted | 116 | 78 | 75 | .741835 | .760736 |
| Separate | Predicted | 104 | 72 | 71 | .741815 | .761531 |
| Joint | Raw | 1 | 0 | 0 | .744241 | .763338 |
| Joint | Equality | 98 | 62 | 35 | .739703 | .760975 |
| Joint | Mode | 107 | 80 | 62 | .741843 | .761909 |
| Joint | Predicted | 110 | 76 | 74 | .742119 | .762401 |

**Source to Roles.** Verification gained 11 and lost two (+1.8 percentage points, +0.42 to +3.42). Verified full programs gained 11 and lost one (+2.0 points, +0.60 to +3.66). Of the nine net verification gains, seven occurred on designs with no change in exact contour status. Mean IoU and F1 rose by .006271 and .005621 using unrounded paired differences. Partners reached the same two success totals as Roles. The contrast with Source cannot identify a contribution from the role labels alone. [Drawings](../reports/position_drawings.csv) · [Intervals](../reports/position_drawing_pairs.csv) · [Transitions](../reports/position_effects.csv) · [Decision](../reports/position_drawing_gate.csv)

**Separate to Joint.** Verification gained four and lost none (+0.8 points, +0.19 to +1.67). Verified full programs gained three and lost none (+0.6 points, 0 to +1.36). Two of the six discrete recoveries became verified full programs. All four verification gains were on designs where Separate proposed an unobserved combination. We have no geometric test of Restricted. Against Partners, Joint gained one verification and lost three, and gained one verified full program and lost two. The paired decision passes its test against Separate. We retain Partners as a simpler geometric baseline. [Drawings](../reports/paired_drawings.csv) · [Intervals](../reports/paired_drawing_pairs.csv) · [Transitions](../reports/paired_effects.csv) · [Decision](../reports/paired_position_drawing_gate.csv)

**Changing the request on Joint.** The predicted commands fixed 4,678 initial seam violations and introduced 88 under the fixed reference match. The final drawing still had 2,232 violations among 10,085 matched seams. Rematching lost 472 initial matches and reassigned 288. Of 150 designs satisfying their own requests, 74 passed verification with the correct full program. Compared with Mode the model gained three verifications and lost seven (−0.8 points, −3.50 to +1.04) but gained 12 verified full programs without a loss (+2.4 points, +1.04 to +3.93). This distinguishes command recovery from general verification. Equality, Mode and predicted projections are interventions on the same drawing. They do not represent separately trained generators.

**Coverage remains unresolved.** None of these five layouts obtained complete geometric correspondence on any of the 42 unfamiliar graphs under predicted projection. The immediate limit for this cohort is the generated set of panels and joins. A consequential next test would change which panels are generated, with a same-image control on a fixed panel set and a count-only control. Measure new-graph recovery before applying the identical order decoder and numerical solver. Retain failures, test whether earlier successes are lost, and require an effect on full-program verification before treating broader graph recovery as a drafting improvement.

## Reproduction

Start with the [server variables and six arguments](heldout-choice-replay.md#commands-on-the-research-server) and [archived transfer](sewn-neighbors-results.md#reproduction). Keep all individual drawings, predictions, reference traces, solver records and image inputs on the research server. The aggregate reports identify the cohort, method and denominator. The private per-case files refer to the same ordered validation manifest using one-based ranks 1–500 and hash-linked parent records. Use fresh stage directories for generation. The final comparison checks the original four geometry tables in this checkout.

```bash
s=experiments/structure
rel="$v/plain_fb1ddfe/transfer_e1629c4"
relations="$rel/full/relations"
fit="$rel/vertex_d795ce8/receiver_7aedf34/full"
vectors="$rel/vertex_d795ce8/receiver_7aedf34/inverse_4ea3e58/prefix_7cc0a1b6/address_855d7633/plan_9a7eafd1/check_78a3613/order_89582e3/assign_d5dd1276/parts_1e4b200b/blind_c33a0efc/verify_41557e29/pool_8aca902a/vectors_81af82e1/full"

twice() {
    "${cpu[@]}" "$@" --first
    "${cpu[@]}" "$@"
}
twice "$s/free_positions.py" "${args[@]}"
twice "$s/draw_positions.py" "${args[@]}" "$relations" "$fit" "$vectors"
twice "$s/evaluate_positions.py" "$star" "$paired" "$refs"
twice "$s/grade_position_drawings.py" "$star" "$paired" "$refs"
twice "$s/audit_position_support.py" "$star" "$paired" "$refs"
twice "$s/paired_positions.py" "${args[0]}" "$star" "$paired"
twice "$s/grade_paired_positions.py" "$star" "$paired" "$refs"
twice "$s/draw_paired_positions.py" "${args[@]}" "$relations" "$fit" "$vectors"
twice "$s/grade_paired_drawings.py" "$star" "$paired" "$refs"
twice "$s/restrict_positions.py" "${args[0]}" "$star" "$paired"
twice "$s/grade_restricted_positions.py" "$star" "$paired" "$refs"
"${cpu[@]}" "$s/check_position_archives.py" "$star" "$paired" "$refs"
python -B -m experiments.structure.plot_positions
```

For an archive replay run the four discrete graders and the archive comparison with `--published` on the completed directories. This recomputes the discrete scores and both sets of geometric summaries. It checks hashes and per-case invariants for geometry. To recompute the original continuous grades from the drawings, run `grade_position_drawings.py` with `--published`. To repeat the additional 97 grades use the two fresh-stage commands for `grade_paired_drawings.py`.

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| Layout | 16fbc008 | f79b834a | 89ac491b |
| Free and projections | 1760eeae | ecc36294 | a630df8d |
| Layout scores | 4f747180 | 7398846f | 1e423d1b |
| Geometry scores | 3d78020a | 190d2b49 | d6282d0e |
| Reachability | 4d9e7fd7 | 397d9228 | 088a9f03 |
| Pair decisions | 88a09a36 | 0bc500fc | bf98adc2 |
| Pair scores | 77e3395c | 68e5c463 | 75c6bea7 |
| Incremental drawings | 24877cfa | 142b1989 | 4114d9b0 |
| Incremental grades | 245aa318 | 7a4941b8 | be4b9eaf |
| Marginal restriction | 2f70d4b4 | c1fd8929 | b5b25121 |
| Restricted scores | e72f24f5 | a0183554 | c12e057e |
| Combined scores | 43be3b7d | Reused pilots | 963c4911 |
