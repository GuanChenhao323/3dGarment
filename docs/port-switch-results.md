# Panel assignment after projection

In the [frozen diagnostic](port-switch.md), changing only the panel assignment in the evaluator reproduced the full F1 change when applied first. Edge matching applied last then contributed zero in aggregate for losses and gains separately. In the opposite order, edge matching contributed −0.000080 and panel reassignment −0.002563 to mean F1 under Late Complete. The attribution depends on order.

| Method and F1 direction | Designs / 500 | Raw ties | Final ties | Small exchanges at both ends | Matched set changed | Duplicate targets |
|---|---:|---:|---:|---:|---:|---:|
| Late loss | 8 | 4 | 3 | 7 | 2 | 2 |
| Late gain | 5 | 3 | 1 | 5 | 0 | 1 |
| Equality loss | 3 | 2 | 2 | 3 | 1 | 2 |
| Equality gain | 3 | 1 | 0 | 3 | 0 | 0 |

These columns overlap. A tie concerns these two assignments only. Small exchanges cost at most 1 mm per replaced pair in either direction. None of the counts estimates the prevalence of ambiguity among unchanged F1 scores. The official score still fails the fidelity criterion. Three solved ties and two changes of matched set fall below the respective decision cutoffs, so the next experiment will reduce movement subject to the original constraints.

[Aggregates](../reports/port_switch.csv) sum case-level costs in micrometres and F1 differences in millionths. With the [S65–66 setup](port-acceptance-results.md#reproduction) run `"${cpu[@]}" "$s/port_switch.py" "$ft" "$star" "$paired" "$refs" --published`. For a fresh run first use `--first`, then no flag.
