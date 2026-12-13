# Where do new sewing graphs disappear?

These are development diagnostics on the same 500 images. We ask two questions. Can the original selection express the right connections on unfamiliar graphs? Can joining connected sets of panels recover designs the generator missed? The first question conditions on generated outputs, the second on reference targets. Their denominators differ.

## Original selections

The [connectivity checks](../reports/generated_connectivity.csv) follow the [neighborhood experiment](neighborhood-transfer.md). The first stage checks the seam count. The next two stages compare degree multisets and test graph isomorphism on sewn panels, retaining loops and parallel edges. Ordered checks the cyclic order of the sewn edges and seam flips. Runs also preserves free edge runs and isolated panels. Exact preserves each free edge separately. The graph key ignores panel names, enumeration and cyclic starting positions. It does not test lengths, curve types or geometry.

| Population | Images | Valid | Seam count | Degrees | Partners | Ordered | Runs | Exact | Complete correspondence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 500 | 485 | 287 | 280 | 275 | 267 | 265 | 183 | 183 |
| Target exact graph absent in training | 111 | 100 | 17 | 12 | 10 | 7 | 7 | 2 | 4 |
| Selected graph absent after collapsing free runs | 54 | 54 | 9 | 8 | 3 | 1 | 1 | 0 | 0 |
| Both | 28 | 28 | 4 | 3 | 1 | 1 | 1 | 0 | 0 |

Complete correspondence checks independently matched seam addresses. It requires compatible panel connections but may tolerate differences in unused edge positions or seam orientation. Among the 54 unfamiliar outputs, 24 had too many stitches and 21 had too few. Even choosing from up to eight original paths with the target in hand recovers the correct multigraph on only seven. An improved relation reader on those same paths would still face missing addresses.

## Reference-aware reconstruction

We independently index the 10,000 training traces at each resolution. Within a connected component, any division of panels in two is determined up to complement by the tree edges crossing it on a fixed spanning tree. [Enumerate](../scripts/connected_seam_cuts.py) at most four such edges, check connectivity of both sides, and count every crossing seam including parallel edges. Each external port retains its position and flip. Reconstruct and verify the graph key for every indexed split. The exact library has 3,393 unique components and 53,666 splits. The collapsed library has 2,164 components and 39,171 splits.

A reference component can be reused whole or assembled from two indexed sides. This diagnostic may choose different sources for every component and use the target to choose the port bijection. The [capacity table](../reports/connected_capacity.csv) gives cumulative counts. The stricter [single replacement audit](../reports/connected_access.csv) checks the same nearest 32 distinct training sequences used by the blind generator, retains the rest of a host intact, requires a distinct donor and checks serialization limits.

| Allowed information and action | Exact hits on 111 unseen targets |
|---|---:|
| Assemble whole training components | 3 |
| Full library, up to two crossing pairs | 32 |
| Full library, up to three | 34 |
| Full library, up to four | 53 |
| Retrieved sources, up to four | 19 |
| One replacement, arbitrary flip-compatible bijection | 19 |
| One replacement, fixed ordered interface | 19 |
| Blind first 64 distinct graphs by source similarity | 1 |

At collapsed resolution the full library covers 28 of 63 unseen targets. With exact keys the restricted reconstruction misses 58 even with all training sources. Retrieval removes another 34. On the remaining 19 the fixed interface suffices, but 18 successful constructions fall outside the shortlist. These are witnesses to availability. The experiment cannot establish that a model can choose those constructions or draw them correctly.

## Blind proposal and scoring protocol

Compare the [consecutive splice](panel-splices.md) with a [connected swap](../scripts/swap_connected_panels.py). The latter retains the rest of the host, including other components. A zero-port swap exchanges a detached component. Otherwise match the panel groupings and flips of the removed and inserted ports in traversal order. Each proposal arm uses the same image neighbors and up to 64 additional streams. Both exclude normalized training streams. Connected swaps also deduplicate exact graphs, so a different serialization of a known graph can still consume a slot. This comparison changes both the move and deduplication.

The original beam decoder is Detached. Historical proposal log probabilities use the older Plain weights. Replaying 64 original paths on eight images gave maximum discrepancies of 0.000000084 and 0.3401 respectively in mean log probability. Use the early score archive only for pool membership and availability. Its mixed ranks are invalid. The [matched comparison](../scripts/draw_connected_comparison.py) rescores every stream under Detached, checks each original score within 0.00001 and replays the first eight original drawings. Native uses mean log probability. [Order](panel-quota.md) adds the image graph regression for selecting a sewing order. Both retain the original beam. Reuse identical winners and draw changed ones with Separate. Independently [rematch the drawings](../scripts/grade_connected_comparison.py), retaining all failures.

The follow-up search keeps the same 32 sources, interface and 64 final slots. Both new arms exclude exact training graphs only from the added proposals. Novel retains the original source ordering. Mask predicts counts of cyclic panel words from the image by kernel ridge regression on the training set. Every letter is free, sewn with flip zero or sewn with flip one. For predicted counts y, retained counts h and inserted counts d, rank by squared distance from h + d to y, using the original order for ties. The implementation includes the interaction 2 hᵀd, which matters for repeated panels. It computes every compatible pair cost before serialization. Report search work separately since the output budget alone does not control it.

## Which additional graphs survive selection?

| Candidates including the original paths | All 500, pool | All, top eight | All, first | Unseen 111, pool | Unseen, top eight | Unseen, first |
|---|---:|---:|---:|---:|---:|---:|
| Original | 269 | 269 | 183 | 5 | 5 | 2 |
| Consecutive | 283 | 260 | 183 | 8 | 5 | 2 |
| Connected | 295 | 268 | 183 | 6 | 5 | 2 |
| Novel | 271 | 268 | 183 | 7 | 5 | 2 |
| Mask | 275 | 268 | 183 | 11 | 5 | 2 |

These counts compare exact contour graphs under the common decoder. The [unscreened proposals](../reports/connected_proposals.csv) and [paired changes](../reports/connected_moves.csv) show 26 additional designs covered by Connected, of which only one has an unseen target. Within the first eight, Connected adds one and displaces two correct graphs. The [ranked draws](../reports/connected_closure.csv) and [paired decisions](../reports/connected_contrasts.csv) show 111 verifications for all arms including both selectors. Adding either proposal source to the corresponding selector changes zero individual verification verdicts.

For Native, adding Connected raises mean IoU from .701204 to .719045. The [fallback breakdown](../reports/connected_fallback.csv) explains the entire difference. The same 485 existing drawings keep their original winners. The 15 previously rejected designs receive drawings with mean IoU .594716. None has complete correspondence. Order with Connected changes 11 existing winners and fills all 15 rejections. Among the original 485 its mean IoU changes from .731010 to .729970.

The [screening pass](../reports/connected_screen.csv) considers 33,767,674 compatible ordered cut pairs. Both Novel and Mask retain 31,490 distinct within-image proposals in total. Novel visits 1,812,181 pairs before stopping. Mask computes all pair costs and visits 4,599,352 in ranked order. In the unseen group each retains 7,104 candidates. Mask alone hits eight targets versus two for Novel. With the original beam included, Mask gains five and loses two against Consecutive. It therefore qualifies for [reranking](../reports/screened_proposals.csv). At collapsed resolution, seven of 63 unseen targets are covered by the merged Mask list, compared with three in the original list.

Neither Native nor Order recovers an additional selected exact graph or a verified design from the new screen. The [changed drawings](../reports/screened_closure.csv) and [paired outcomes](../reports/screened_moves.csv) include the original failures. Mask changes 15 Native selections and 30 Order selections. All 15 rejections are filled. The single additional T2 pass under each selector has incomplete correspondence.

### Rendering only the correct graph proposals

As a diagnostic, use the target to select the exact hits among the additional candidates. [Separate draws](../reports/screened_hits.csv) all eight Mask hits, with mean IoU .613473 and pair F1 .679955. Only one is complete and verified. That candidate ranked second under Native and did not win under Order. Its 20 predicted seams use equality. The graph occurs in training after collapsing free edges. All three matches whose collapsed target was unseen failed complete correspondence. Neither of the two Novel hits verified. The two methods together cover nine distinct designs.

The [assignment audit](../reports/screened_assignment.csv) compares the independent geometric panel assignment with assignments consistent with a graph isomorphism. In the seven incomplete Mask drawings the geometric assignment is incompatible in all seven. Together they require at least 28 changed panel assignments. Placement regularization within a 2 mm total contour cost increment restores complete matching on two. Forcing a minimum-cost graph-compatible panel assignment restores four. Even then the independent edge matching finds only 172 of 190 seams. None of these diagnostic assignments changes a scored outcome. Given both the proposal and geometry bottlenecks, we do not expand the retrieval budget. A subsequent structural model needs to preserve the role of each panel and the placement of its sewn edges through geometric prediction.

## Replay

Use the [neighborhood archives](neighborhood-transfer.md#replay) and the [serial proposals](panel-splices.md#reproduction). P is the completed prediction root and X is the neighborhood root. Use the paths to the two trained models from [generated context](generated-context.md#reproduction) as Prior and Completed, corresponding to A/full/fit and C/full there. Set Z to a fresh directory in the server home. Keep all per-image files there. The index pilot uses 128 training examples. The access pilot stops after three eligible targets. The two reference-hit diagnostics use the first two eligible images. Other pilots use eight images. The fallback table is regenerated in the [closure analysis](closure-cross.md#replay).

```bash
set -euo pipefail
run_both scripts/audit_generated_connectivity.py "$PAIR" "$REF" "$P" "$X/read" "$X/grade" "$Z/base"
run_both scripts/index_connected_panels.py "${args[1]}" "$Z/library"
run_both scripts/audit_connected_capacity.py "$PAIR" "$REF" "$Z/library" "$Z/base" "$Z/bounds"
run_both scripts/propose_connected_panels.py "${args[@]:0:4}" "$J/blind" "$Z/blind"
run_both scripts/score_connected_panels.py "$PAIR" "$REF" "$Z/library" "$P" "$Z/base" "$J/blind" "$Z/blind" "$Z/bounds" "$Z/pools"
run_both scripts/audit_connected_access.py "$PAIR" "$REF" "${args[1]}" "$Z/blind" "$Z/pools" "$Z/access"
paths=("$P" "$J/blind" "$Z/blind" "$F/draw")
run_both scripts/draw_connected_comparison.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$Prior" "$Completed" "${paths[@]}" "$Z/draw"
run_both scripts/grade_connected_comparison.py "$PAIR" "$REF" "${paths[@]}" "$Z/draw" "$Z/pools" "$Z/grade"
run_both scripts/screen_connected_panels.py "${args[@]:0:4}" "$Z/blind" "$Z/screen"
run_both scripts/score_screened_panels.py "$PAIR" "$REF" "$Z/library" "$Z/blind" "$Z/pools" "$Z/screen" "$Z/screen_grade"
run_both scripts/draw_screened_panels.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$Prior" "$Completed" "$P" "$Z/blind" "$Z/screen" "$F/draw" "$Z/screen_draw"
run_both scripts/grade_screened_panels.py "$PAIR" "$REF" "$P" "$Z/blind" "$Z/screen" "$F/draw" "$Z/screen_draw" "$Z/screen_grade" "$Z/draw" "$Z/grade" "$Z/final"
run_both scripts/trace_screened_hits.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$PAIR" "$REF" "$Z/screen" "$Z/screen_grade" "$Z/draw" "$Z/hits"
run_both scripts/audit_screened_matches.py "$PAIR" "$REF" "$Z/hits" "$Z/screen_grade" "$Z/screen_draw" "$P" "$Z/matches"
cmp reports/connected_screen.csv "$Z/screen_grade/all/proposals.csv"
cmp reports/screened_hits.csv "$Z/hits/all/closure.csv"
cmp reports/screened_assignment.csv "$Z/matches/all/indices.csv"
for table in proposals closure moves; do
  cmp "reports/connected_$table.csv" "$Z/grade/all/$table.csv"
  cmp "reports/screened_$table.csv" "$Z/final/all/$table.csv"
done
cmp reports/connected_contrasts.csv "$Z/grade/all/contrasts.csv"
cmp reports/generated_connectivity.csv "$Z/base/all/connectivity.csv"
cmp reports/connected_capacity.csv "$Z/bounds/all/capacity.csv"
cmp reports/connected_access.csv "$Z/access/all/capacity.csv"
```
