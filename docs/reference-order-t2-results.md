# S325. Reordering the target can remove a T2 pass

[Design](reference-order-t2.md) · [Counts](../reports/reference_order_t2.csv) · [Production calls](../experiments/structure/reference_order_t2.py) · [Constructed example](../tests/test_reference_order_t2.py)

A reference serves as both drawing and target. Only the target has a supplied declaration graph. In the second run we reverse the target panel dictionary, keeping names, shapes, edge indices, stitch addresses and declarations fixed. The [production transfer function](../sewable/eval/sewability.py) performs the matching. The T2 decision requires a nonempty match and a checked result for every stitch. The matcher has no way to distinguish some centered outlines by its shape cost alone.

| Development set | Images | Complete before → after | T2 before → after | Complete T2 before → after |
|---|---:|---:|---:|---:|
| All | 500 | 500 → 246 | 282 → 216 | 282 → 181 |
| Unfamiliar contours | 111 | 111 → 26 | 33 → 13 | 33 → 11 |
| Unfamiliar graphs | 42 | 42 → 4 | 13 → 2 | 13 → 1 |

The direct checker reproduces the [S323 correspondence result](height-target-order-results.md) case by case. On 257 designs the matched seam records changed. Three of those retained complete coverage. The original order matched all 14,266 stitches. Reversal left 2,053 without a declaration, invoking equality. Of these 813 failed the fallback check. Some were on designs that already failed before reversal.

Across 500 designs the 66 lost T2 passes consist of 61 with at least one failed equality fallback and no failed matched seam, plus five with no remaining match. There were no gains. All 66 outcomes changed without changing the cut or seam. To recover those two groups in the private archive, restrict to rows with original T2 = 1 and reverse T2 = 0, then partition on reverse no_match and the presence of fallback_fail and declared_fail.

![Two equal-size cuffs exchange their assigned reference panels](../paper/target_order.svg)

The [test case](../tests/test_reference_order_t2.py) retains a third seam so a loss of T2 cannot be attributed to the nonempty-match requirement. With two equal cuffs, switching the matches turns a valid 1.25 gather into an equality error of 45 mm. With one cuff 2 mm taller the two orders agree. No dataset is required to reproduce this example.

## Interpretation

The 218 failures in the original reference order are distinct from this effect. The reference patterns retain the known disagreement between the decoded geometry and the harvested targets. The order test alone cannot establish an effect on a difference between generators. [The paired development check](paired-target-order.md) tests that separately. Keep the primary order and the reserved protocol unchanged.

## Reproduction

Use the [S323 environment](height-target-order-results.md#reproduction). Run the command as written, then separately with `--published`, `--full` and `--full --published`. For a receipt and table check without recomputing the checker, use the second command.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.reference_order_t2 "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.verify_assignment_studies "$star" reference f05ee84a0cf23f979bb0ed44438dea77b826a02e71af5a72757dcfdc8a3c9948
```

Code a839fc5a. Pilot 4f20b207, full f05ee84a0cf23f979bb0ed44438dea77b826a02e71af5a72757dcfdc8a3c9948.
