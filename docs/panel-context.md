# Does the drawing network use cross-panel information?

These are exploratory, single-seed comparisons on the same 500 development images as the [geometry controls](geometry-controls.md). We kept the 15 generator rejections and left the formal 2,000-design comparison sealed. The generated Plain actions determine the panels, boundary orders and stitches. The frozen Separate predictor supplies the same rule program in every drawing arm. No reference enters generation or solving.

## Controlled comparison

We fitted three chord prediction heads from identical initial weights, with the same batches and independent closure loss. The pilot used 128 training images for two epochs. The full run used 10,000 training images and 301,662 joins per epoch for 18 epochs. The frozen predictor sees training actions during fitting, so the context is an in-sample prediction on training inputs. Inference uses generated actions. We checked that the program matches the archived Separate output.

All three heads allocate the same 200 inputs. Unused channels are zero. The first 156 already include local geometry across the stitch. Own adds 12 statistics of the predicted panel, including vertex and stitched edge counts, chord sums, centered moments and extents. Peer adds the corresponding descriptors of the panels across the incoming and outgoing edges. Feed adds eight values. These are signed removal fractions at the two edges and total requested shortening and receipt for each of the three panels. A donor with predicted ratio r contributes its initial chord times (1 − 1/r) to the transfer. Free edges send no message.

Muted uses the trained Feed weights with just these eight inputs zeroed at inference. All variants still use the predicted ratios for closure and final projection. Only the latter step has a 10 mm L1 movement budget from each arm's own closed pattern. The historical Separate head (base) has a different input width.

| Drawing | Complete | Verified | Exact and verified | T2 | IoU | Pair F1 | Violations on frozen addresses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separate | 183 | 111 | 78 | 179 | .7012 | .7127 | 969 |
| Own | 182 | 112 | 79 | 181 | .7019 | .7112 | 972 |
| Peer | 175 | 107 | 73 | 179 | .7006 | .7099 | 969 |
| Feed | 177 | 108 | 75 | 182 | .7017 | .7115 | 973 |
| Muted | 176 | 108 | 75 | 182 | .6984 | .7068 | 969 |

The [scores](../reports/panel_context_500.csv) use independent matching in each arm. The last column separately fixes all 9,015 original Separate seam addresses, counting missing predictions as failures. The [paired comparisons](../reports/panel_context_pairs.csv) use 10,000 paired design bootstrap samples with seed 1212 and 95% percentile intervals. Repeated development comparisons limit interpretation.

Feed gained two verified cases and lost one against Peer (+0.2 percentage points, interval −0.4 to +1.0). Peer gained one and lost six against Own. Feed improved mean IoU by .003287 over Muted, with 18 new cut failures and four recovered. Every T2 and verified decision stayed identical under muting. Among 111 unseen graphs, Own, Peer and Feed verified four, three and four respectively. We retain Separate as the reference implementation. The additional summaries provide little evidence of improved verification.

## Sensitivity to panel correspondence

For 183 images the generated contour graph matched the target exactly. Only two came from unseen graphs. We measured agreement on this subset at the initial match. Directed requires a complete stitch bijection with all final seam-line residuals within 3 mm at those addresses, preserving donor direction. Verified additionally checks T2, cutting and stability after rematching.

[Permuting](../reports/panel_permutations.csv) the rows and columns of the centered Chamfer assignment 16 times per design changed completeness for 58 references matched to themselves and 31 Separate drawings. Of the 52 originally incomplete Separate drawings only three admit a graph-compatible panel map at the same cost. A privileged graph-compatible minimum-cost map gives 180 complete and 88 directed passes. It uses reference structure and is diagnostic only.

We bounded each verdict across panel bijections within 1e-8 mm of the minimum **summed** cost. Edge matching within each panel pair stays deterministic. For a partial injection we minimize remaining cost by linear assignment. To seek a pass, branch on an unfixed panel involved in a failed seam, since changing other panels alone cannot repair it. To seek a counterexample, force the possible assignments of each seam's one or two panels and test a feasible completion. Small exhaustive cases include accumulated tolerance errors.

| Source | Complete, original | Complete range | Directed, original | Directed range | Directed with placement tie break |
|---|---:|---:|---:|---:|---:|
| Reference | 183 | 125–183 | 138 | 105–138 | 138 |
| Equal | 133 | 102–133 | 58 | 41–58 | 55 |
| Separate | 131 | 100–131 | 79 | 61–79 | 76 |

[Placement](../reports/optimal_panel_maps.csv) minimizes summed translation distance among permitted maps. The [contrast bounds](../reports/optimal_panel_bounds.csv) allow opposing choices independently in the two arms. Separate minus Equal ranges from −33 to +29 for completeness and +3 to +38 for directed passes. These bounds exclude variation in edge tie handling. They say little about generalization. On the 88 nonmodal cases within this subset, Separate passes the directed check once and Equal never does.

## Do the native references satisfy their declarations?

[Direct evaluation](../reports/native_reference_tolerance.csv) uses each reference's original stitch addresses and the declared long side without assignment or projection. In the 183 exact graphs all direct decisions agreed with the original self-match. Across all 500 references, 652 of 14,266 seams exceeded 3 mm (414 equality, 25 ease, 213 gather). Of these, 120 exceeded 30 mm. A declaration can disagree with the stored outline. This check alone cannot assign the discrepancy to drafting, harvesting or serialization.

The [stratification](../reports/native_reference_strata.csv) preserves the original comparisons. Among 289 designs satisfying every native directed condition, Separate verified 85 versus 69 for Equal (21 gains, five losses), while T2 passed 124 versus 149. The other 211 had 26 versus 23 verified and 55 versus 93 T2 passes. The reversal persists in both strata. We keep all cases and the original evaluation. The next diagnostic should compare native geometry and declarations before and after conversion, especially for the largest residuals, before changing relation supervision.

## Reproduction

Use the [signed feed](signed-feed.md#reproduction) and [geometry control](geometry-controls.md#reproduction) archives. Set N to a new folder under the server home. Keep all weights, records and generated drawings there. Only the aggregate CSVs enter the repository.

```bash
set -e
"${py[@]}" scripts/train_panel_context.py "${args[@]}" "$F/full" "$N/small" --small
"${py[@]}" scripts/train_panel_context.py "${args[@]}" "$F/full" "$N/full"
run_both() {
  "${py[@]}" "$@" --first
  "${py[@]}" "$@"
}
run_both scripts/draw_panel_context.py "${args[@]}" "$F/full" "$N/full" "$P" "$F/draw" "$N/draw" --workers 3
run_both scripts/grade_panel_context.py "$PAIR" "$REF" "$N/draw" "$F/draw" "$H/grade" "$F/grade" "$N/grade" --workers 4
run_both scripts/audit_panel_permutations.py "$PAIR" "$REF" "$F/draw" "$F/grade" "$N/permutations"
run_both scripts/certify_panel_maps.py "$PAIR" "$REF" "$F/draw" "$G/draw" "$G/grade" "$N/permutations" "$N/certificate"
run_both scripts/audit_reference_tolerance.py "$PAIR" "$REF" "$G/grade" "$N/permutations" "$N/native"
python -B -m pytest -q -p no:cacheprovider tests/test_panel_context.py tests/test_optimal_panel_maps.py tests/test_panel_context_tables.py
```
