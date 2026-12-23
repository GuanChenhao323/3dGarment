# How much of the intended graph was in the four proposals?

[Protocol](port-recombine.md) · [Counts](../reports/port_recombine.csv) · [Code](../experiments/structure/port_recombine.py)

We recombined the four frozen S62 proposals within each image and generator. Enumeration was complete in all cases. Each column after the denominator counts designs with at least one witness. The profile column is an optimistic upper bound.

| Target set | Model | N | Original four | Recombined | Multiplicities only | Local profiles |
|---|---|---:|---:|---:|---:|---:|
| All | Plain | 500 | 368 | 378 | 378 | 379 |
| All | Typed | 500 | 365 | 376 | 376 | 378 |
| Unfamiliar contour | Plain | 111 | 41 | 45 | 45 | 46 |
| Unfamiliar contour | Typed | 111 | 41 | 46 | 46 | 48 |
| Unfamiliar graph | Plain | 42 | 6 | 7 | 7 | 7 |
| Unfamiliar graph | Typed | 42 | 6 | 8 | 8 | 8 |

For each target panel we count self stitches and collect its sorted connection multiplicities to other panels. If an assembly gives the correct graph, each target panel must have its profile available at a distinct slot. We maximize the number of panels that can be assigned this way even when the chosen options point to inconsistent partners. For the 42 images both arms lacked 193 profile assignments summed over designs. Only one design per arm was short by exactly one. Even this optimistic test admits no extra target beyond recombination on this subset. This identifies missing local choices within these particular short lists. It does not establish a limitation of the full vocabulary. In [S59](port-panel-results.md) 38 of the 42 had at least one possible boundary in that vocabulary.

The comparison uses targets solely to measure availability. No deployable increase follows from a witness. Reordering or mixing the same four proposals cannot add four hits on the 42 in either arm. The next test must change which local panels enter the list. With the [server variables](port-panel-results.md#replay), use `"${cpu[@]}" "$s/port_recombine.py" "$ft" "$star" "$paired" "$refs" --published` to replay. For a fresh run replace the flag with `--first` and then run without a flag.
