# Which alterations can the generated pattern authorize?

[Ease completion](ease-completion.md) changed the written instructions on an existing drawing. This study asks whether those instructions change an action. Suppose the other piece has already been cut. A maker wants to shorten a specified edge, keeping every other edge length fixed. An incorrect approval would produce a pair outside the independently declared tolerances.

## Scope and protocol

We used the frozen Separate solutions on 500 development images. The 111 designs with complete, stable matching and verified geometry supplied 1,926 pairs. The other 389 designs provided no eligible output for this conditional study. An edit cannot rescue an invalid generation here. The 2,000 test inputs remain untouched.

We registered the [single-endpoint trial](../reports/daily/2026-12-14.md) before running it. Both sides of each stitch were queried independently from the same original drawing. Each request shortens one edge by 5% of its current length, capped at 10 mm. All policies receive the same geometry, stitch addresses, and request. No reference information enters construction or approval. We use the prior verified cohort and frozen correspondences for eligibility and evaluation. Retaining addresses across the edit avoids a second shape match. This measures neither automatic re-identification nor fit to a new body.

1. [Move one vertex](../scripts/shorten_one_edge.py) to an intersection of circles centered on the fixed ends of the edited edge and its neighbor. Apply a direct similarity to the target and a rotation to the neighbor. The search examines both endpoints. Pick the smallest displacement bound that passes T1, with a 10 mm Euclidean budget relative to the solved drawing. For Béziers the maximum control displacement bounds the entire curve. For circular arcs we bound the linear displacement by the diameter times the operator norm and add any translation.
2. In the [follow-up](../scripts/relax_alteration.py), keep every successful first edit. For failed cross-panel attempts, move the first endpoint along its neighbor's circle by a chord of half the requested reduction, 2.5, 5, 7.5 or 10 mm. Use the circle construction for the second endpoint. Try both orders. This is a finite search. Failure does not prove geometric impossibility.
3. Accept the request when the selected predicted rule's directed seam-line residual is at most 3 mm. The original arm uses equality on non-gathers. The other point estimates keep the generated gather instructions. We independently require the reference directed residual at most 3 mm and no whole-pattern T2 failure. All other lengths are preserved. We record false approvals even if the policy also approves many good changes.

Of 3,852 requests, 1,088 were within a single panel and could not keep the opposite panel fixed. The [first trial](../reports/alterations.csv) constructed 1,250 edits. Of 415 independently feasible edits, the original retained 337 and the program retained 401. All 64 gains concerned shortened receiving edges. Gains occurred on 37 designs. The cost was 30 incorrect approvals on 14 designs. The [paired intervals](../reports/alteration_pairs.csv) use 10,000 whole-design bootstrap samples with seed 1212. Divide micro-units by one million for changes in counts per eligible design. Counts on the same design are correlated.

## Additional geometry freedom and cautious approval

The [second trial](../reports/alteration_relaxed.csv) recovered 1,000 more drawings, including 64 feasible edits. The remaining 514 cross-panel requests stayed blocked. Of 2,250 constructed edits, 479 met the independent criteria. Results below pool both passes. In the CSV, additional counts all newly constructed requests. Initial contains the remaining requests, including those still blocked.

| Approval policy | Feasible retained | Feasible declined | Incorrectly approved | Designs with any incorrect approval |
|---|---:|---:|---:|---:|
| Original | 362 | 117 | 0 | 0 |
| Measured training labels | 463 | 16 | 65 | 30 |
| Measured, 4% minimum | 455 | 24 | 13 | 6 |
| Program training labels | 463 | 16 | 34 | 16 |
| Program direction with fixed 5% cap | 463 | 16 | 51 | 22 |
| Program and measured 4% agree | 455 | 24 | 9 | 5 |
| Empirical support, measured | 436 | 43 | 7 | 3 |
| Empirical support, program | 436 | 43 | 0 | 0 |
| Always approve | 479 | 0 | 1,771 | 106 |

The point prediction chooses a role and a conditional median cap. A different decision is to ask how many training declarations would permit the requested pair of lengths. [Replay](../scripts/replay_alterations.py) uses the exact canonical action stream and slot if observed, falling back to the local sewing context only when absent. It normalizes donor order, includes gather observations and evaluates each training rule at the proposed lengths. We preserve original approvals. Additional permission requires at least five observations and 90% support. Observations in a local context can share a training design. This vote fraction has no guarantee of calibrated risk.

The [support grid](../reports/alteration_support.csv) compares the actual approved requests. Both sources retained the same 436 feasible requests. Relative to the original, the program vote added 74 requests on 38 designs across 18 canonical streams. All gains came from exact stream matches. Across the full pipeline, images with any retained feasible edit increased from 66/500 to 87/500. The seven extra errors for measured supervision all belonged to one stream on three designs. For a minimum of 20 observations and 90% support, both policies retained the same 428 edits with zero observed errors. Neither the grid nor the 4% comparator is an independent test. These data do not establish a lower population error rate or generalization to unseen structures.

## Downstream checks

[Export](../scripts/export_alterations.py) replayed all 135 program approvals beyond the original on 53 designs before separating outcomes. The [boundary audit](../reports/alteration_exports.csv) checks written metric DXF layer 14, independent file audit, and triangulations at 25 and 10 mm. We kept the original edge boundaries by index, then remeasured the polylines against the reference instructions. All 101 feasible edits stayed within 3 mm. Each of the 34 false approvals still had a failing seam in all three representations. There were no file or mesh audit failures. The maximum error column compares predicted discretized lengths with readback at the same sampling, not with analytic lengths. Static agreement does not assess XPBD contact, closure or drape.

## Replay on the research server

Continue from the [ease completion commands](ease-completion.md). Keep outputs in private home directories. Each script runs first with `--first` and then with the cached pilot. Choose fresh output directories A, B and D. The first two pilots use eight eligible designs and the export pilot uses three designs with additional approvals. Generated case files stay on the server. Temporary DXF files are removed on leaving each export.

```bash
set -euo pipefail
sources=("${roots[@]}" "$EaseRun/blind" "$LabelRun/blind" "$Sweep/blind")
run_both scripts/audit_alterations.py "$PAIR" "$REF" "${sources[@]}" "$A"
run_both scripts/replay_alterations.py "$PAIR" "$REF" "${sources[@]}" "$A" "${args[1]}" "$P" "$B"
run_both scripts/export_alterations.py "${sources[@]}" "$A" "$B" "$D"
cmp reports/alterations.csv "$A/all/edits.csv"
cmp reports/alteration_pairs.csv "$A/all/effects.csv"
cmp reports/alteration_relaxed.csv "$B/all/relaxed.csv"
cmp reports/alteration_exports.csv "$D/all/exports.csv"
"${py[@]}" scripts/summarize_edit_support.py "$B" "$P" | cmp reports/alteration_support.csv -
```

## Paired dynamics

[Simulate](../scripts/drape_alterations.py) the original solved pattern once per design and each newly approved edit separately. The mesh is rebuilt on each drawing. We hold the predicted rigid placement parameters, procedural mannequin, 25 mm spacing and default cotton settings fixed. Each Warp CPU simulation runs for 240 frames without early stopping at a static detection. Closed-seam welding is disabled. The static field indicates any detection during the run. The initial state is recorded before integration. Frame indices 39 and 239 are the end of the zero-gravity phase and the last frame.

The [independent readback](../scripts/score_drape_alterations.py) recomputes per-stitch maximum separation, P95 absolute stretch over both sides of the seam, vertex inclusion in the body, nonlocal triangle intersections excluding sewn neighbors, and the highest vertex. A highest vertex below y = 0 indicates complete fall below the body. These are diagnostic signals. Even their joint absence does not certify fit or drape. The primary comparison counts edits whose target seam has a maximum gap of at most 3 mm in the final frame, separated by independent 2D feasibility. We also record the 1 mm threshold. Paired codes give the original indicator first and the edited indicator second. Aggregate rows count requests, reusing the original simulation for each edited address on a drawing. Failed runs are counted separately. The 53 drawings include 135 requests. Keep the 53 original runs and 135 edited runs on the server.

With S and R set to fresh directories under the private home, start with the first design and verify its states before proceeding. The parent directories A, B and D come from the commands above.

```bash
export CUDA_VISIBLE_DEVICES="" WARP_CACHE_PATH="$HOME/.cache/warp"
for flag in --first ""; do
  "${py[@]}" scripts/drape_alterations.py "${sources[@]}" "$A" "$B" "$D" "$S" $flag
  "${py[@]}" scripts/score_drape_alterations.py "$S" "$B" "$D" "$R" $flag
done
```

### What the simulation actually closes

The [readback](../reports/alteration_drape_closure.csv) checked all 188 trajectories, including the 53 unedited drawings and the 135 additional approvals. Every simulation ran for 240 frames. The endpoint metric is the maximum Euclidean distance between paired mesh nodes on the requested seam. The 2D criterion concerns the lengths and the declared relation between them. Both thresholds are 3 mm, but the quantities have different physical meanings.

| Edited requests | Count | Target closed at frame 39 | Target closed at 239 | All seams closed at 239 | Entirely below body at 239 |
|---|---:|---:|---:|---:|---:|
| Within the independent 2D constraints | 101 | 19 | 96 | 84 | 93 |
| Outside the constraints | 34 | 18 | 34 | 26 | 27 |
| Total | 135 | 37 | 130 | 110 | 120 |

[Within the same request](../reports/alteration_drape_paired.csv), the final closure indicator changed from open to closed twice and never from closed to open. Both gains were on feasible edits. All 34 false approvals already had a closed target seam on the original and retained a closed target seam after the edit. Of the 130 edited requests with a closed target seam, all 130 showed at least one issue among body penetration, nonlocal intersections and complete fall. The supported subset of 74 in the table denotes statistical support for the instruction by training data. It has no physical attachment.

The [unique parent analysis](../reports/alteration_drape_parents.csv) counts each unedited drawing once. By the end of the zero-gravity phase, all 53 drawings had a vertex within 3 mm of the capsule mannequin, none had a vertex inside it and 35 had nonlocal intersections. The median highest vertex was 1,037 mm above the origin. At frame 239, 46 unedited drawings lay completely below y = 0. The same failure accounts for 122 of the 135 request-weighted baselines. Across 44 designs all of their edits fell. This failure also affects the unedited drawings and prevents a conclusion on wearable drape.

### Temporary support diagnostic

The [GarmentCode simulator](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/meshgen/garment.py) can apply a vertical attachment to the labeled lower interface using a body waist height. Our anonymous predictions lack this label. We used a [separate mechanical probe](../scripts/probe_drape_support.py). Among designs whose unedited frame-39 top was below 1,200 mm, select the first two feasible and first two infeasible requests in fixed order, taking at most one per drawing. Selection does not use final positions.

Replay the edited pattern, checking the original mesh, initialization and seam indexing and matching the archived frame-39 state within 0.0001 mm. Select the vertices on unsewn edges within 20 mm vertically of the highest such vertex. From frames 40 to 139 maintain each selected vertex's own height after each substep, with horizontal movement free. Release all constraints from this intervention for frames 140 to 239. These vertices need not be waist vertices. We neither supply the ground-truth placement nor claim that the probe implements a waistband.

All four original unassisted runs fell. [With temporary support](../reports/alteration_support_probe.csv), none lay below the body at frame 139, but all four still had nonlocal intersections. One target seam was closed then. By frame 239 after release, all four had fallen and three target seams were closed. Median maximum target gap was 17.052 mm at frame 139 and 0.322 mm at frame 239 after release. These are different instants under different loads. Four cases cannot identify an effect of support alone on seam gap. The probe supplies no reason to replace the registered unassisted results with supported runs.

Use the original variables above and fresh directories Parents and Hold under the server home. The first support simulation is a one-design pilot. The full run reuses it.

```bash
run_both scripts/audit_drape_parents.py "$S" "$R" "$Parents"
run_both scripts/probe_drape_support.py "${sources[@]}" "$A" "$B" "$D" "$S" "$R" "$Hold"
cmp reports/alteration_drape_closure.csv "$R/all/closure.csv"
cmp reports/alteration_drape_paired.csv "$R/all/paired.csv"
cmp reports/alteration_drape_parents.csv "$Parents/all/composition.csv"
cmp reports/alteration_support_probe.csv "$Hold/all/closure.csv"
```
