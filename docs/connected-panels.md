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

## Replay

Use the [neighborhood archives](neighborhood-transfer.md#replay) and the [serial proposals](panel-splices.md#reproduction). P is the completed prediction root and X is the neighborhood root. Use the paths to the two trained models from [generated context](generated-context.md#reproduction) as Prior and Completed, corresponding to A/full/fit and C/full there. Set Z to a fresh directory in the server home. Keep all per-image files there. The index pilot uses 128 training examples. The access pilot stops after three eligible targets. Other pilots use eight images.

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
cmp reports/generated_connectivity.csv "$Z/base/all/connectivity.csv"
cmp reports/connected_capacity.csv "$Z/bounds/all/capacity.csv"
cmp reports/connected_access.csv "$Z/access/all/capacity.csv"
```
