# S375. Does supervision on predicted sewing plans improve transfer?

[Registration](exposed-chord-training.md) · [Training errors](../reports/chord_fit.csv) · [Development scores](../reports/exposed_scores.csv) · [Paired changes](../reports/exposed_pairs.csv) · [Decision](../reports/exposed_gate.csv)

## Same chord, different context

The [training-only study](generated-chord-support-results.md) identified 139 of the first 1,024 training images where the planner changed the discrete boundary, preserved the order of sewn edges and admitted exactly one target for every sewn edge. For each we transported both the target chord and the declared instruction to its new address. Swapping the two stitch endpoints reverses the donor code for ease and gathering. No unsewn edge receives a chord target.

Teacher uses the annotated sequence and Exposed uses the predicted sequence. They share the image features, Coupled model, training declarations, 7,444 chord targets, two output dimensions and ridge penalty. For each sewn edge, append a constant to the frozen 156-dimensional Coupled input at its starting vertex and normalize the row to unit length. For this matrix X, the target Y is the difference in mm between each training chord and the head's vector before allocation and closure. Solve (XᵀX + 10I)W = XᵀY separately for Teacher and Exposed. During generation add the resulting correction, clipped to 10 mm Euclidean norm, to each sewn vector, then run the original relation allocation, closure and projection. Clipping a vector does not bound the change in integrated vertex coordinates. The solver's motion limit is 10 mm L1 from each arm's own generated drawing.

For development, neither head sees the transported targets or training declarations. All arms reuse the same 500 image-generated action sequences, predicted stitch partners and predicted Aligned instructions. We require exact reconstruction of the frozen Free and original A drawings before projecting either adapted output.

## Training checks

The two normal equations held at the archived fits. For Teacher, RMS error in its own training context fell from 62.388 to 61.115 mm before clipping and 61.693 mm after. Its clipped mean distance increased from 31.587 to 31.981 mm. Exposed RMS fell from 69.331 to 67.663 mm before clipping and 68.624 mm after. Its clipped mean increased from 33.453 to 33.978 mm. Clipping affected 1,306 and 1,802 vectors respectively. The [influence analysis](chord-influence-results.md) explains why reducing the squared objective can hurt most garments. [Paired context checks](chord-context-results.md) and [numbering interventions](chord-origin-results.md) use only the training split.

## Independent development evaluation

All 500 images produced a valid proposal and a solver result in every arm. There were no generation, instruction or solver rejections. Each arm starts from the same predicted panel and stitch plan. Moving coordinates can change its correspondence to the target. Complete counts refer to the initial geometric assignment. T2 allows missing pairs. Verification additionally requires completeness, cut validity, reference lengths and stable matching. Joint also requires correct instructions and self compliance. See the [original comparison](joint-command-drawings-results.md).

| Arm | Stage | Complete | Full commands | T2 | Verified | Joint | Cut failures | IoU | Stitch F1 | Chamfer (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | raw |199|103|165|102|96|87|0.742961|0.771791|17.220|
| Original | final |199|103|173|108|102|85|0.742787|0.768351|20.448|
| Teacher | raw |201|101|166|100|94|82|0.737671|0.769943|17.466|
| Teacher | final |201|101|174|106|100|82|0.737361|0.769542|17.608|
| Exposed | raw |201|101|165|101|94|84|0.736970|0.769557|17.370|
| Exposed | final |201|101|173|107|100|84|0.736842|0.771533|17.474|

Relative to Original, Exposed gained nine complete correspondences and lost seven. For Joint it gained two and lost four. Relative to Teacher it gained and lost seven complete correspondences and gained and lost two Joint passes. Projection fixed 74 and introduced six seam failures for Exposed, compared with 69 and eight for Original and 64 and eight for Teacher. These are seam counts on each arm's own initial assignment. Among 10,057 initially matched Exposed stitches, 90 lost the match and 40 changed reference after projection. For Original those counts were 162 and 38 of 10,126.

The mean Chamfer distance of Exposed was lower after solving than that of Original. Before solving it was higher. [Three failed cuts in Original](chamfer-change-results.md) accounted for nearly all of its increase after solving. Treat the reduction cautiously. Mean IoU dropped by 0.005945 relative to Original, beyond the 0.002 margin. Mean F1 rose by 0.003182.

### Where did the extra matches go?

| Population | Images | Complete, Original / Teacher / Exposed | Verified | Joint |
|---|---:|---:|---:|---:|
| Sewn order only |125|63 / 63 / 66|29 / 28 / 30|26 / 25 / 27|
| Complete boundary |211|132 / 134 / 132|77 / 76 / 75|74 / 73 / 71|
| No signed match |164|4 / 4 / 3|2 / 2 / 2|2 / 2 / 2|
| Unfamiliar contour |111|14 / 15 / 16|8 / 8 / 8|7 / 7 / 7|
| Unfamiliar panel graph |42|2 / 2 / 2|1 / 1 / 1|1 / 1 / 1|

Only the first three rows form a partition. Exposed reached the three-match margin against Teacher on the sewn-only group (four gains, one loss). Two net losses on complete boundaries and one on unsigned plans erased those gains. On unfamiliar contours two extra matches over Original left the seven Joint successes unchanged, design by design.

The registered decision is to stop this adapter. Exposed met the sewn-only margin and the cut criterion. It missed the five-match requirement against each control, nondecreasing Joint success and the shape margin. The result concerns a frozen coordinate head with a small linear correction and in-sample plans from one image planner. It does not establish what end-to-end training under predicted topology would do.

## Paired uncertainty and replay

We resampled the 325 reference contour groups with replacement 10,000 times (NumPy seed 375), retaining the full set of rows from each sampled group. These descriptive percentile intervals use the ratio of total change to the number of sampled images. Development comparisons follow earlier work on these images.

| Exposed minus control | Original, estimate [95% interval] | Teacher, estimate [95% interval] |
|---|---:|---:|
| Complete (percentage points) |+0.40 [−1.26, +2.12]|0.00 [−1.30, +1.38]|
| Joint (percentage points) |−0.40 [−1.39, +0.59]|0.00 [−0.80, +0.81]|
| Cut failures (percentage points) |−0.20 [−1.76, +1.32]|+0.40 [−0.57, +1.40]|
| IoU |−.005945 [−.007341, −.004571]|−.000519 [−.001192, +.000146]|
| Stitch F1 |+.003182 [−.003853, +.010269]|+.001991 [−.004346, +.008701]|

We checked both 500-record archives, parent bindings and aggregate tables. We regenerated the drawings and scores for 15 distinct paired cases including the first eight, the last, and the first available changes in both directions for complete matching, Joint and cutting versus the two controls. All reproduced. Fit receipts begin b3c58002 and f10dcebd, drawing receipts 8104f903 and 950905d2, and grading receipts 570dd4d2 and 972678f6.

## Reproduction

Use the [S374 training archive](generated-chord-support-results.md#reproduction), the [S349 model paths](joint-command-drawings-results.md#reproduction), the [S356 shell helpers](both-endpoints-results.md#reproduction) and the S363 grades. Run each stage from the research checkout with a separate private experiment root. The inference modules take the same cached inputs as S349. Only the grade and verification stages take a reference path.

```bash
fit=("$ft" "$data" "$serial" "$plain" "$relations" "$vectors/full" "$star")
stages train_exposed_chords "${fit[@]}"
run train_exposed_chords "${fit[@]}" --full --published
weights=$(receipt exposed_chord_fit)
run audit_exposed_fit "${fit[@]}" "$weights"
inputs=("$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired")
stages draw_exposed_chords "${inputs[@]}" "$weights"
drawings=$(receipt exposed_chord_draw)
stages grade_exposed_chords "$star" "$paired" "$refs" "$drawings"
run verify_exposed_chords "${inputs[@]}" "$refs" "$(receipt grade_exposed_chords)"
# Optional fresh replay of every generation and independent evaluation
run draw_exposed_chords "${inputs[@]}" "$weights" --full --published
run grade_exposed_chords "$star" "$paired" "$refs" "$drawings" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_train_exposed_chords.py tests/test_chord_fit_tables.py tests/test_exposed_tables.py
```
