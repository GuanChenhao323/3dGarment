# Does preserving alternatives for panel and stitch counts help?

[Local substitutions](panel-interfaces.md) could reach the reference panel and seam counts for 81 of the 111 unseen contour graphs. Only 67 retained such a candidate. We tested how much this gap matters downstream, using the same 500 development designs and the same number of proposals per image.

## Blind search and evaluation

We give the best Local substitution for each count pair absent from the original list priority over other substitutions. The Local vote and original tie order apply among representatives. Fill remaining slots in Local order and retain the original order of shared proposals. Twenty-three designs have more new count pairs than available slots. With 7,469 replacements among 29,895 added streams, both budgets remain equal. Enumerating representatives requires extra search work. No reference counts enter generation.

Native maximizes the existing decoder score. [Order](panel-paths.md) adds the image kernel regression score to select a sewing order with orientation, then maximizes the native score within that order. We use the same training split of 10,000 designs, regression parameters and image features. The scoring code independently reconstructs each new edit and checks every selected action stream. It reuses identical drawings, renders 17 new streams with Separate, and retains all designs in each denominator.

| 111 unseen contour graphs | Both counts | Degrees | Cyclic masks | Exact graph | Native exact | Order exact |
|---|---:|---:|---:|---:|---:|---:|
| Original lists | 65 | 42 | 14 | 8 | 2 | 2 |
| Local | 67 | 42 | 16 | 9 | 2 | 2 |
| Count priority | 81 | 43 | 16 | 9 | 2 | 2 |
| All single edits on eight hosts | 81 | 51 | 23 | 13 | — | — |
| All single edits on all hosts | 99 | 58 | 35 | 17 | — | — |

The first four columns count lists with at least one feasible candidate for each criterion. Degrees denote the multiset of sewn edge counts per panel. A cyclic mask includes free edge positions up to rotation. Exact graph matching also checks seam partners and flips. Two candidates may satisfy different columns.

[Observed results](../reports/panel_quota.csv) show that only one of the 14 newly count-correct unseen lists also has the right degrees. None has the correct masks. On the 62 designs with unseen oriented order, count coverage rises from 26 to 37 but exact graph coverage stays at two. Across 500 designs count priority adds two exact graphs to previously unsuccessful lists and loses one. Native changes eight winners and Order changes eleven. Relative to Local, neither changes any individual verdict for selected exact graph, T2 or verification.

| All 500 | Exact | Complete | Verified | Exact and verified | T2 | IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native Local | 183 | 184 | 112 | 78 | 180 | .7174 | .7264 |
| Native count priority | 183 | 184 | 112 | 78 | 180 | .7171 | .7261 |
| Order Local | 185 | 187 | 113 | 78 | 177 | .7264 | .7391 |
| Order count priority | 185 | 186 | 113 | 78 | 177 | .7265 | .7391 |

The [paired results](../reports/panel_quota_pairs.csv) separate changing the list from changing the selector. On Local, Order improves mean IoU by .00905 and mean pair F1 by .01273 compared with Native. Verification gains four and loses three. Estimates use 10,000 paired bootstrap samples with seed 1212. Repeated development comparisons and training uncertainty limit inference.

## Post-hoc single-edit bounds

The [reference-aware enumeration](../reports/panel_quota_capacity.csv) removes the proposal cap after selection. For each host cut we index compatible donors by required block size and number of occupied edges. If the exterior already precludes the target degree or mask multiset, that edit cannot recover the exact graph. For each new feasibility level we save a reconstructed edit and verify exterior seam identity. We also expand from the first eight distinct hosts to every original host, with the same donors and one edit of at most five panels. Of the 14 newly count-correct lists, even all hosts allow only three with the right degrees, two with correct masks and one with an exact graph.

This rules out solving the unseen graph problem by reranking this particular single-edit family alone. We will keep the prior controls. A future structural decoder should be able to change several connected panels together and create new sewn positions. The experiment does not bound other decoders or establish component-library novelty.

## Reproduction

Use [the interface setup](panel-interfaces.md#reproduction), including the kernel scoring and Order archives from the panel path experiment. Set Q to a fresh directory under the server home. Use the same run_both function for the eight-case pilot and 500-case pass.

```bash
run_both scripts/predict_panel_quota.py "${args[@]:0:4}" "$A/full/fit" "$C/full" "$B/guided" "$V/blind" "$V/draw" "$I/propose" "$L/kernel" "$Q/blind"
run_both scripts/draw_panel_quota.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$Q/blind" "$V/draw" "$Q/draw"
run_both scripts/grade_panel_quota.py "$PAIR" "$REF" "$B/guided" "$V/blind" "$V/draw" "$I/propose" "$L/kernel" "$Q/blind" "$Q/draw" "$I/draw" "$I/grade" "$L/redraw" "$L/recheck" "$I/rank" "$Q/grade"
run_both scripts/audit_quota_capacity.py "$PAIR" "$REF" "$B/guided" "$V/blind" "$V/draw" "$Q/grade" "$I/rank" "$Q/limit"
python -B -m pytest -p no:cacheprovider -q tests/test_panel_quota.py tests/test_panel_quota_tables.py
```
