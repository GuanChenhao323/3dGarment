# Whole-panel propagation on the common equality parent

[Plan](pinned-resize.md) · [Attempt totals](../reports/pinned_resize.csv) · [Paired estimates](../reports/pinned_resize_pairs.csv) · [Solver](../experiments/structure/pinned_resize.py)

The 59 Program outputs that verified after equality projection supplied 888 resize attempts. The remaining 441 of 500 inputs were unavailable. We reproduced every [previous proposal](program-ease-edit-results.md), including 28 zero spans, one cut failure on the fixed panel and 242 edits that passed without any further change. The following results hold the edited panel fixed and check all originally assigned independent requests. No rematching, fit evaluation or simulation is involved.

| Response | Independent passes | Parent mean | Additional passes / losses against Hold | Mean movement in mm | Successes without extra motion |
|---|---:|---:|---:|---:|---:|
| Hold | 242 | 26.77% | 0 / 0 | 0 | 242 |
| Ratio | 450 | 50.46% | 209 / 1 | 11.700 | 5 |
| Loose | 359 | 40.89% | 118 / 1 | 8.557 | 225 |
| Equal | 629 | 71.22% | 387 / 0 | 9.109 | 208 |
| Emitted | 608 | 69.00% | 366 / 0 | 7.513 | 234 |
| Lookup | 592 | 65.82% | 350 / 0 | 7.381 | 234 |
| Release | 478 | 52.90% | 237 / 1 | 9.883 | 32 |
| Retrieved | 473 | 51.94% | 231 / 0 | 9.634 | 33 |
| Reverse | 435 | 47.49% | 194 / 1 | 10.669 | 19 |

Movement sums absolute x and y changes across all unpinned vertices. Average attempts within a parent first, counting zero spans with zero movement, then weight parents equally. The 10 mm cap applies per vertex. Success is independent of the response's own compliance. For example, Ratio can miss its stringent 0.01 mm target and still satisfy a reference that allows 3 mm. The aggregate motion and max_motion columns sum micrometre values over attempts, including the per-attempt maximum for max_motion.

## Does relaxing a measured ratio help?

Release retains the measured ratio except on parent-compatible emitted ease requests. Against Ratio it gained 31 successes and lost three. The mean difference across parents was +2.44 percentage points with a 95% interval of [+0.78,+4.48] resampling parents and [+0.11,+6.17] resampling the 21 generated stitch graphs. Among 447 common successes on 54 parents it saved 2.317 mm per edit on average, with graph interval [0.927,4.256] mm saved. Against Retrieved it gained seven and lost two, a parent mean difference of +0.95 points. Release meets the [advance rule](pinned-resize.md). It does poorly against Equal, losing 153 and gaining two.

Emitted and Lookup use the original full commands wherever the starting geometry satisfies them. Emitted gained 18 successes and lost two against Lookup. Equal gained 23 and lost two against Emitted. On their 606 shared successes Emitted used 1.633 mm less motion than Equal on average. This tradeoff is conditional on having selected parents that already verified after equality projection. We [check other starting drawings](resize-parents.md) before attributing it to the general merit of equality.

## Reproduction

Use the [8B development paths](verification-paths-results.md#reproduction), the original direct address predictions and the [peer study](program-ease-edit-results.md#reproduction). The records store all 500 ranks. The pilot uses the first eight eligible parents, starting at rank 11, with 136 attempts. Each pilot row is recomputed in the full pass. Omit the publication flag to populate fresh output.

```bash
draw="$Large/address_65cde9b2/canonical_fd036c34/inputs/generated"
args=("$star" "$Validation" "$draw" "$Large/peers_2e1b8066")
taskset -c 27 "$py" -B "$s/predict_pinned_resize.py" "${args[@]}" --published
taskset -c 27 "$py" -B "$s/grade_pinned_resize.py" "${args[@]}" --published
```
