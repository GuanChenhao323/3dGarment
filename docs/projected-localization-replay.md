# Replaying the five closure projections

Use the private research server environment and the variables in [S205](sewn-spacing-replay.md). [S206](closure-localization-results.md) is the source of the scoring addresses and paired image groups. The [S207 plan](projected-localization.md) fixes all five arms. To verify existing artifacts after publication, append `--published` to each of the following commands in order. The first command checks the sealed solution indices and dependency hashes in that mode. It does not run the solver again. Normal generation repeats archived controls on the first eight images.

```bash
set -euo pipefail
taskset -c 27 "${cpu[@]}" -m experiments.structure.project_localized_closure "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.screen_projected_closure "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_projected_closure "$star" "$paired" "$refs"
```

The projection step reads only the old drawings, controls and their receipts. Each output stores a pointer to an identical input or a new solution. Reuse requires exact equality of the full drawing and ordered instructions on the same image. For Late and Late Equal the neutral source is the same unclosed drawing. The old arm named Separate supplies the learned equality and gather requests.

The screen reconstructs all five solutions, verifies the pre-projection grades against S206 and measures the peak L1 vertex displacement in each drawing. Its movement table reports the mean of those peaks over valid solutions in micrometres. It uses solved shapes and original references on the fixed signed addresses. Each image contributes at most one pass per arm. The before and after columns count complete passes, and the fixed and lost columns report changes of those passes.

The independent grader uses the original geometric assignment and post-solve checks. It reuses geometry scores for three controls from [the budget comparison](blind-radius-results.md). It reconstructs the instruction metrics from the original traces with the executed codes, omitting the later ease annotations in that comparison. It recomputes all three controls end to end for the first eight images. The transfer table partitions fixed-map passes by the first independent failure. A signed Joint pass outside the screen is recorded separately. T2, signed verification and the fixed-map screen measure different properties.

In both sets of paired tables, the signed contrast is the arm minus its control. Positive cut-failure differences are adverse. The intervals are in millionths, with separate columns for resampling images and target orders. For fidelity, gain and loss count images with a higher or lower value. The decisions use unrounded sums before division by cohort size.
