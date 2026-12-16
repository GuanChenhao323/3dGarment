# Can correct counts recover the missing jacket layout?

A controlled diagnosis on the 16 [external sleeveless jackets](external-fronts.md#raw-header-audit). Keep the existing hash order and the original neutral prompt and front render. The two frozen adapters decode the same two batches of eight. Re-decode the free control in this precise order, since the original run mixed families in each batch. Record any changes from the earlier run.

1. **Free** uses the standard greedy grammar with no target information.
2. **Panels** forces the value 3 and its following separator in the initial panel count field. The model chooses the stitch count.
3. **Both** also forces the value 4 and following separator in the stitch count field.

The latter two interventions use reference information. Neither supplies coordinates, seam addresses, panel names or sewing rules. Preserve all raw outputs including grammar dead ends and truncations. Each group keeps all 16 attempts per adapter. The same cap of 8,192 includes the forced tokens. Read scores only after both arms have finished.

The primary diagnostic is complete stitch recovery under the original geometric matching of raw generated drawings. Also report exact unsigned cyclic graph, matching panel adjacency with multiplicities independent of panel names, count recovery, cut checks, IoU, stitch F1 and the optimistic bound across tied assignments. Recount the complete matches after the original equality, lookup and emitted projections. The external data provide no independent seam intent. No T2 claim is possible.

If correct counts do not recover panel adjacency, investigate the generator's allocation of stitch partners. If adjacency is present but the unsigned cyclic graph is absent, inspect boundary subdivision and stitch addresses. When both agree, separate placement and edge matching from decoding errors. Only an image-conditioned predictor can support a deployment claim. This retrospective test cannot establish generalization outside these 16 images.

## Results on the frozen adapters

The [raw and projected totals](../reports/jacket_count_scores.csv) and [paired differences](../reports/jacket_count_pairs.csv) retain all 16 attempts in every row. The two free batches reproduced every original raw string, including one Geometry and two Program dead ends. There were no length truncations. No projection recovered all four reference joins on any design, even at the optimistic bound over equally good panel assignments.

| Adapter | Supplied counts | Decoded | Correct adjacency | Sewn order | Reference joins matched / 64 | Mean IoU | Mean stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Geometry | None | 15 | 0 | 0 | 0 | .404 | .000 |
| Geometry | Three panels | 16 | 0 | 0 | 4 | .570 | .050 |
| Geometry | Both | 16 | 16 | 15 | 3 | .622 | .047 |
| Program | None | 14 | 0 | 0 | 0 | .359 | .000 |
| Program | Three panels | 16 | 0 | 0 | 8 | .604 | .100 |
| Program | Both | 16 | 5 | 5 | 9 | .609 | .141 |

Giving only the panel count produced 96 stitches in each arm across the 16 drawings. No drawing predicted four. Giving both counts raised IoU on all 16 inputs in each arm. All 32 drawings with both counts passed the cut checks, yet none matched the full unsigned cyclic graph or even the multiset of per-panel edge counts. IoU includes zero for rejected drawings and missing reference panels. Changing the number of panels alone can improve this measure.

## Which edges are missing?

We compared three descriptions of a boundary. The full graph retains every edge. The gap graph contracts each maximal run of unstitched edges to one edge. The sewn order removes those runs entirely. All three keep stitch partners and cyclic direction, ignoring stitch flip, panel names and the start vertex. With both counts provided, neither arm matched the gap graph on any of the 16 inputs. The discrepancy survives arbitrary subdivision of free spans.

For each reference join, use the original panel and edge Hungarian assignments on centroid-aligned geometry. Count the first applicable error from left to right. [Edge accounting](../reports/jacket_role_scores.csv) uses all 64 joins per adapter.

| Adapter | At least one edge lacks a match | Both mapped, at least one left unsewn | Both sewn to other partners | Correct |
|---|---:|---:|---:|---:|
| Geometry | 21 | 36 | 4 | 3 |
| Program | 21 | 30 | 4 | 9 |

An absent match reflects the fixed assignment, which has no distance cutoff. A reference edge may correspond visually to a portion of a longer generated curve. With this metric and these coordinates, an oracle allowed to choose any edges could recover at most 43 of 64 joins and complete at most two Geometry and one Program designs. Keeping the selected edges and changing partners alone cannot complete any design.

## Training support and a planar construction

The [paired inventory](../reports/jacket_support_scores.csv) verifies identical panels and stitches for both objectives. There are zero three-panel targets in 10,000 training and 500 development designs. The training split contains 539 two-panel designs, including 146 with two stitches. This imbalance suggests a mechanism for the early count error. Its causal effect would require a training intervention.

We enumerated four-panel rings whose connections alternate between one and two stitches. For each of the two single connections, we tried fusing its panels and opening the opposite single connection. Fusion requires a reversed, straight, equal-length pair with an explicit equality declaration. Rotate and translate one piece to align the edges, remove the common edge and follow the remaining boundaries. Reindex the four surviving stitch instructions, including donor side and amount. Reject a change in any retained length or instruction residual above 0.00001 mm. Test the resulting cut geometry. No image or external reference enters this transformation.

Of [1,310 attempts on 655 designs](../reports/jacket_edit_scores.csv), 1,003 failed the direction or declaration condition and 55 failed cutting. Of 252 accepted edits, 191 passed the retained length requirements. Restricting the source to drawings that already pass cutting and all declared residuals at 3 mm yields the same 191 passing edits from 101 sources. All retained joins in this subset are plain. [Serialization checks](../reports/jacket_transfer_scores.csv) found no change in cut or length decisions. These 191 edits have twelve distinct full graphs and eleven edge-count multisets. None matches the full reference graph. All share the [same gap graph](../reports/jacket_role_training.csv) as the 16 jackets. The 16 references themselves share a single gap graph, so this is evidence of one newly reachable structure.

The transformation changes the garment. It supplies 2D sewing supervision only. Reusing the original rendering as an image label would be incorrect. Placement, sleeve openings, finishing and drape require separate checks.

## Can a learned selector recover the joins?

We kept the geometry from **Both** and changed which edges were sewn. Three new selectors consider all cross-panel pairs and use maximum weight matching with exactly four pairs, without reusing any edge. Adding one dummy node for every unused edge and requiring a perfect matching enforces this count. We retain the generator's raw output as a fourth comparator.

* **Length** minimizes the sum of absolute length differences divided by the longer edge in each pair.
* **Original** fits class-balanced logistic regression to all cross-panel candidates on the 101 source drawings.
* **Edited** fits the same regression to their 191 transformed drawings. Each source contributes total weight one across its variants.

The regressors use normalized chord midpoint, absolute midpoint, unsigned chord direction and span, log length, log panel dimensions and a curve flag. The pair features concatenate sums, absolute differences, products and relative length mismatch. Standardize with weighted statistics and a .01 scale floor. Minimize weighted binary cross entropy plus .005 times the squared coefficient norm, excluding the intercept. No panel name, opening label or external seam enters fitting. The two training sets have the same sources but different numbers of joins, candidates and panel layouts. This comparison cannot isolate a single factor in the transformation.

| Generated geometry | Raw | Length | Original | Edited | Edited vs raw, wins / losses / ties |
|---|---:|---:|---:|---:|---:|
| Geometry | 3 | 0 | 0 | 8 | 8 / 3 / 5 |
| Program | 9 | 1 | 1 | 8 | 1 / 2 / 13 |

Cells report [matched joins out of 64](../reports/jacket_rewire_scores.csv). [Paired comparisons](../reports/jacket_rewire_pairs.csv) count drawings. Edited beats Original on both arms, but loses one join overall relative to raw Program. Correct panel adjacency falls from 16 to zero and from five to one respectively. None recovers a complete drawing. Keep the original comparison unchanged. These selectors address unsigned pairing only and do not transfer the generator's construction instructions to new partners.

## A per-panel capacity bound

A cyclic panel with *s* distinct sewn edges and *r* nonempty free runs requires at least *s + r* boundary edges when each stitched address consumes a whole edge. Every sewn edge must be present and every intervening run needs at least one other edge. If all panels have a free run, extra edges can subdivide any free run. For a fixed gap graph the exact combinatorial deficit is the minimum over assignments of panels of the sum of positive deficits on individual panels. It ignores placement and lengths, so meeting this bound gives no guarantee of geometric agreement.

All 191 transformed training drawings require at least 4, 4 and 8 edges respectively. The independent reference gap graph agrees. The back has four sewn edges separated by four free spans. Two fronts each have two sewn edges and two free spans. [None of the 32 generated drawings with correct counts](../reports/jacket_capacity_scores.csv) can realize this structure with any reassignment of whole edges. Geometry needs two more segments on all 16 drawings. Program needs two more on 14 and one more on two. A drawing with three six-edge panels has 18 edges overall and still lacks two on the back.

This bound rules out recovering the gap graph by moving endpoints or reassigning addresses alone. It does not rule out four hits under a geometric matcher that ignores free runs. The next experiment should let a seam address specify an interval along a curve. Split the outline at predicted interval endpoints without moving it. Compare against the same split budget placed uniformly and report geometric matches, gap recovery, cut checks and false added subdivisions. Keep count information identical across conditions and withhold reference positions. This exploratory family cannot serve as a fresh test set.

## Reproduction

Use the [external study environment](external-fronts.md) and its sealed archives. Keep the existing hashes and a fresh output location for each new run. The historical GPU wrapper checks the study locks, the authorized device and the original interruption conditions. Skip that line for an existing sealed jacket decode. The remaining steps use one CPU thread and the user's private output directory. Reuse completed stages.

```bash
bash scripts/run_jacket_headers.sh "$(command -v python)" "$Study" "$Fits" "$Validation" "$Original" "$External" 043fce40
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH"
python -B scripts/grade_jacket_headers.py "$External" --study "$Study"
for flag in --first ""; do
  python -B scripts/grade_jacket_headers.py "$External" --pred "$Original" --grade "$Grade" ${flag}
done
for stage in audit_jacket_support measure_panel_surgery; do
  for flag in --first ""; do
    python -B scripts/$stage.py "$Study" "$External" ${flag}
  done
done
for stage in check_surgery_transfer jacket_edge_roles; do
  for flag in --first ""; do
    python -B scripts/$stage.py "$External" "$Original" "$Grade" ${flag}
  done
done
python -B scripts/learn_jacket_pairs.py "$Study" "$External"
for flag in --first ""; do
  python -B scripts/grade_jacket_pairs.py "$External" "$Original" "$Grade" ${flag}
done
python -B scripts/jacket_span_capacity.py "$External"
python -B -m pytest -q -p no:cacheprovider tests/test_jacket*.py tests/test_fuse_and_open.py tests/test_learn_jacket_pairs.py
```
