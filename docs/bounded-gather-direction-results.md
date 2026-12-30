# S370. Does a learned direction help execute a new gather?

[Protocol](bounded-gather-direction.md) · [Coverage](../reports/direction_coverage.csv) · [All stops and movement](../reports/direction_edits.csv) · [Solver](../experiments/structure/bounded_gather_direction.py) · [Paired check](../experiments/structure/audit_gather_direction.py)

## Changing the requested ratio

We kept all 500 original image predictions. On 159 designs the generator issued no gather. The remaining 341 each admitted a change on the longest eligible receiving edge. All 341 changes increased the requested ratio by 25 mm divided by the initial receiving length. No unchanged drawing satisfied the new requirement along with all the other instructions and cutting checks. The prescribed change refers to the **requested** donor length evaluated at the original receiving length. It does not pin the receiving edge.

All three arms start at the same solved Aligned drawing and use a 10 mm L1 displacement budget from that drawing for vertices and curve controls. We allowed at most five linear programs per edit. A successful edit must satisfy the actual curve checks at 3 mm on every command and pass cutting. We use the new image-conditioned proposal only to choose the first chord directions. The reflected control reverses each angular change. No reference values or target garment selections enter these edits.

| First direction | Passed on 341 | Passed on 260 initially clean and compliant | Successful in one step | LP calls on 341 | Mean total vertex movement (mm) | Mean absolute receiving length change (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Original |218|217|145|486|14.778|12.649|
| Predicted |218|217|147|485|14.773|12.662|
| Reflected |218|217|135|500|14.782|12.629|

The movement means use the 218 successful edits. Total movement sums the L1 distances across vertices on each drawing. Individual vertices and controls moved at most 10 mm. A length between two moving endpoints can change by more than 10 mm. Across all three arms, the largest absolute change in receiving length on a success was 17.124 mm. **Zero successes held that length within 3 mm.**

The same 66 cases failed the first linear program in every arm. Thirteen per arm exhausted the five iterations, one introduced a cutting defect and 43 retained a cutting failure despite passing the solver checks. None were invalid, degenerate or unresolved by the LP implementation. Among 260 initially clean and compliant drawings, 32 failed the first linear program and eleven exhausted the iterations. First-step successes differ, but the final success sets coincide exactly. The predicted direction failed the registered improvement criterion.

Without projection, all 341 neural proposals were available, 225 passed the commands and cutting, and only 56 of those also stayed within the movement limit at micrometre precision. All 225 came from the initially clean and compliant group. These proposals do not count as successful bounded edits in our comparison.

## Actual material change

We added a [post hoc readback](../experiments/structure/readback_gather_edit.py) to distinguish a new ratio from a request for 25 mm of additional material. It restores every successful edit from its original drawing and absolute vertex motions, then checks the recorded commands, cutting and displacements. We compare donor length before and after the edit in millimetres.

An optimistic bound isolates a limitation of the motion model. Each endpoint moves up to 10 mm in L1. Thus the change in the donor chord lies in a diamond of radius 20 mm. Under the solver's similarity transform the edge length scales with chord length. The norm is convex, so the maximum over the diamond occurs at one of its four vertices. We evaluate all four and subtract the original length. A frozen chord permits zero growth. Ignoring control point limits, neighboring edges and other constraints can only enlarge this bound. When the bound is below 22 mm, a measured increase of 25 ± 3 mm is impossible under this model. The converse need not hold.

| Successful edits | Mean donor change (mm) | Largest donor growth (mm) | Donor changed by at most 3 mm | Mean receiver change (mm) | Receiver change range (mm) |
|---|---:|---:|---:|---:|---:|
| Original, 218 |+1.803|12.641|157|−12.649|−17.124 to −5.192|
| Predicted, 218 |+1.785|12.636|158|−12.662|−17.124 to −5.185|
| Reflected, 218 |+1.833|12.629|156|−12.629|−17.124 to −5.195|

All 341 upper bounds were below 22 mm. The largest was 20.0162 mm to four decimal places. No successful edit increased the donor by 25 ± 3 mm. For the 217 initially compliant successes with predicted directions, the mean changes were +1.794 and −12.664 mm. Reducing the receiving length accounts for most of the response. This is compatible with the original ratio request. A designer asking for more material with a fixed receiving edge would need an explicit length target and a different feasible set. This bound is specific to these curves, their similarity transform and the chosen movement budget. It says nothing about a newly generated contour or independently movable controls.

## Reproduction

Use the [S368 shell variables and helpers](early-gather-transfer-results.md#reproduction) and the original S349 archives. The experiment requires no S365 corrections or reference directory. Each active case must reproduce both original coordinate heads with the same predicted stitch addresses. Every edit is computed from its own predicted program. The archived proposal is excluded from the allowed motion for scoring.

```bash
args=("$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired")
stages bounded_gather_direction "${args[@]}"
run bounded_gather_direction "${args[@]}" --full --published
run audit_gather_direction "$star" "$(receipt bounded_gather_direction)"
run readback_gather_edit "$star" "$(receipt bounded_gather_direction)"
python -B -m pytest -p no:cacheprovider -q tests/test_bounded_gather_direction.py tests/test_direction_tables.py tests/test_readback_gather_edit.py
```

Pilot and full receipts begin bfe7897d and 03a23935. The full replay regenerates both coordinate predictions for each active case and reruns the three bounded solves. The two readback scripts operate on the verified archived records.
