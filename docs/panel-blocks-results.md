# Hiding a panel and its links together did not recover more programs

[Protocol](panel-blocks.md) · [Blind predictions](../scripts/predict_panel_blocks.py) · [Grading](../scripts/grade_panel_blocks.py) · [Counts](../reports/panel_blocks.csv) · [Paired effects](../reports/panel_blocks_effects.csv)

**Keep the original Typed planner.** Grouping by true incidence in the model's vocabulary gained no complete programs and lost one compared with matched random groups. The paired change was −0.2 percentage points, with 95% resampling intervals of [−0.6, 0.0] by image and [−0.65, 0.0] by signed contour group. These development data do not establish equivalence.

The [previous experiment](masked-plans-results.md) showed how confidently predicted panel masks and link choices can both exclude the same design. We let a trained completion model reconsider every discrete choice. For every potential panel, we hid its own decision and all its incident seam bundles from the predicted context. We averaged the two endpoint logits for links between different panels, pooled over their operation vectors and solved one cover. A self seam receives one vote. All information came from the same image and its first-pass predictions. Scores and masks are private.

Random permuted link memberships, preserving the number of votes per link and the counts of loops, occupied slots and visible hints in every group. It has the same computational budget. Self withheld only the predicted slot itself and used more forward evaluations. These comparisons change inference on the identical model. Original is a different trained model without the completion pathway.

| Method | Multigraph | Ordered | Also type | Also donor | Also 3 mm | Exact structure | Named hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 308 | 296 | 212 | 199 | 113 | 180 | 8,146 |
| First pass | 314 | 303 | 210 | 195 | 109 | 186 | 8,239 |
| Previous second pass | 319 | 308 | 206 | 194 | 110 | 185 | 8,173 |
| Block | 315 | 303 | 208 | 196 | 110 | 183 | 8,161 |
| Random | 313 | 302 | 207 | 194 | 111 | 182 | 8,150 |
| Self | 317 | 306 | 205 | 193 | 110 | 184 | 8,148 |

All 500 images returned valid discrete plans. The cumulative instruction columns allow renaming, preserve cyclic order and flips, and ignore free edges. Exact structure keeps the free edges, without checking amounts or coordinates. Named hits use 14,266 target instructions at fixed addresses.

**Did the intervention actually change decisions?** [All 500 score arrays changed](../reports/panel_blocks_changes.csv) between Block and Random. The structural choices differed on 46 images and the commands alone changed on 49 others. There were five gains and three losses at the directed stage. The final 110 successes for Block were identical to those for both Self and the previous second pass. Random added one. Against Original, Block gained seven and lost ten.

On 111 unfamiliar contours, all three new methods recovered three complete programs. On the 42 unfamiliar panel multigraphs, Block and Random differed on nine structures and eight additional command sets. Only one Block plan and two Random plans preserved the sewn order. Neither recovered all types on any of these 42 images. Both promotion criteria failed. We stopped varying hint arrangements for this fit. This test does not rule out training a different model with explicit neighborhood information.

## Reproduction

Use the same paths and shell environment as [the frozen masked fit](masked-plans-results.md#reproduction). Run on CPU with one thread.

```bash
twice scripts/predict_panel_blocks.py "${args[@]}"
twice scripts/grade_panel_blocks.py "$star" "$paired" "$refs"
```

On an existing installation replace each `twice` with `"${cpu[@]}"` and append `--published`. Both full commands reproduced the private receipts and public tables. The [tests](../tests/test_panel_blocks.py) compare the pruned cover objective against exhaustive enumeration, perturb hidden target labels, check randomization and verify aggregate counts. The [daily record](../reports/daily/2026-12-20.md) identifies the runs.
