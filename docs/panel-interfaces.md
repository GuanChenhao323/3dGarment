# Swapping panel groups while preserving external seams

This experiment tests which structural errors can be repaired by recombining predictions for a single image. All 500 development images are included. The [Native control](panel-paths.md) ranks the union of the Plain beam and the Conditional list. This differs from Plain alone. No reference graph, declaration or garment identifier is supplied to proposal selection.

## What can change

For each image, order the original candidates by native score, collapse duplicates that differ only in endpoint storage order and retain the first eight distinct streams as hosts. Every distinct stream also supplies donor blocks of one to five consecutive panels with at least one external seam. A prefix must replace a prefix and a suffix must replace a suffix.

* Locked requires matching panel indices, the complete lists of pending flip bits on both sides, and the ranks of the consumed pre-existing seam ends among the remaining external ends.
* Local requires agreement only on the ordered flip bits of the arriving seams in consumption order and departing seams in opening order. These also agree under Locked. Local allows a different number of panels and unrelated seams to bypass the edit. For each arriving seam, the replacement pointer is the host's rank among remaining external ends plus the number of currently open internal donor ends.

One donor vote per distinct normalized block and interface per stream has weight (1 + r/8)⁻² for zero-based distinct rank r. Multiply the summed vote by the host weight and break ties by host rank, host interval, donor rank and donor interval. Enforce the existing limits of 320 actions and 128 simultaneous openings. Remove original and duplicate normalized sequences. Keep up to 64 new candidates per arm. The Detached decoder compares the mean action log probabilities of the additions and the old winner. Ties favor the old winner.

An independent scan reconstructs all edge pairs, checks untouched exterior connections, internal donor pairs, external attachment order and orientation, and confirms the selected score. We reuse unchanged Separate outputs and redraw 19 distinct changed choices across both arms. Verification uses independent correspondences after the same geometric procedure. All metrics retain the original denominator.

## Results

| Method | Added streams | Changed winners | Lists with exact graph | Selected exact | Complete | T2 | Verified | Exact and verified | Panel IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 0 | 0 | 283 | 183 | 183 | 181 | 111 | 78 | .7170 | .7253 |
| Locked | 22,263 | 11 | 311 | 183 | 184 | 181 | 112 | 78 | .7163 | .7248 |
| Local | 29,895 | 12 | 298 | 183 | 184 | 180 | 112 | 78 | .7174 | .7264 |

[Structural counts](../reports/panel_interface_topology.csv) show that 7,508 Local proposals change panel count and 15,312 change at least one external pointer. These sets overlap. More permissive interfaces compete for the same 64 slots. On 111 unseen contour graphs, lists containing the correct graph increased from 8 to 12 and 9 respectively. All three selected two exact graphs. On 62 unseen oriented sewing orders, all three selected zero exact graphs.

[Whole designs](../reports/panel_interface_drawings.csv) show one new verification and no loss per arm, with no change in exact verified designs. On the unseen nonmodal subset, all three have zero complete matches in 93 cases. [Paired estimates](../reports/panel_interface_pairs.csv) give a +0.2 percentage point change in verification for each arm, with a 95% percentile interval of 0 to +0.6 points and exact two-sided sign p = 1. Intervals use 10,000 paired resamples of designs with seed 1212. They exclude training variation and development selection. We retain the control.

## Where candidates disappear

The [post-hoc audit](../reports/panel_interface_ranking.csv) orders the union by native score and keeps the first copy of each storage-normalized sequence. Multiple sequences may describe the same contour graph. Only 2 of the 28 newly covered Locked designs had an exact graph among the first eight. None of the four newly covered unseen designs reached those slots. All three arms have five unseen designs with an exact graph among the first eight. New candidates can displace existing successes at a fixed cutoff.

A separate enumeration removes the 64-addition limit while retaining the same hosts, donors, edit width and grammar. It checks two necessary or sufficient events separately. Correct panel and seam counts are necessary for graph equality. Recovering the reference sequence after normalization is sufficient, but graph equivalence can also occur under a different serialization. The audit does not compute uncapped graph recall.

| 111 unseen designs | Both counts retained | Both counts reachable | Serial retained | Serial reachable | Exact graph retained | Exact in first eight |
|---|---:|---:|---:|---:|---:|---:|
| Native | 65 | 65 | 7 | 7 | 8 | 5 |
| Locked | 67 | 68 | 11 | 11 | 12 | 5 |
| Local | 67 | 81 | 8 | 11 | 9 | 5 |

For Local, 14 designs lose a feasible count pair at truncation. Another 30 cannot reach the correct counts via any allowed single edit. Even if all retained graphs were perfectly reranked, Locked could recover at most 12 of the 111 exactly. The next comparison should preserve the same budget, reserve alternatives across panel and seam counts, and separately test whether an image-conditioned score can select newly available graphs. Both coverage and selection must improve before drawing broader conclusions.

## Reproduction

Use the [panel path setup](panel-paths.md#reproduction), including its previous control score, run_both function and frozen weights. Set I to a new directory under the server home. Run each eight-case pilot before its full development pass. The last command reads reference structures only after the selections are frozen.

```bash
run_both scripts/predict_panel_interfaces.py "${args[@]:0:4}" "$A/full/fit" "$C/full" "$B/guided" "$V/blind" "$V/draw" "$I/propose"
run_both scripts/score_panel_interfaces.py "$PAIR" "$REF" "$B/guided" "$V/blind" "$V/draw" "$I/propose" "$V/grade" "$L/score" "$I/score"
run_both scripts/draw_panel_interfaces.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$I/propose" "$V/draw" "$I/draw"
run_both scripts/grade_panel_interfaces.py "$PAIR" "$REF" "$I/draw" "$I/score" "$V/grade" "$I/grade"
run_both scripts/audit_panel_interfaces.py "$PAIR" "$REF" "$B/guided" "$V/blind" "$V/draw" "$I/propose" "$V/grade" "$I/score" "$L/score" "$I/rank"
```

Check the published tables with `python -B -m unittest tests.test_panel_interface_tables`. The small interface tests also require the project environment and scripts directory on PYTHONPATH.
