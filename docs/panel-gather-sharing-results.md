# S266. Sharing a gather ratio by panel side breaks 24 feasible designs

[Protocol](panel-gather-sharing.md) · [Grouping](../experiments/structure/panel_gather_groups.py) · [Scoring](../experiments/structure/panel_gather_sharing.py) · [Table](../reports/panel_gather_sharing.csv) · [Gate](../reports/panel_gather_gate.csv)

## Protecting existing requests

Global predicted every connection, operation and donor correctly on 221 of 500 development images under signed matching. We grouped predicted gathers before consulting any labels. Within the directed set, 114 designs contained 626 gathers and 107 contained none. Each comparison uses the same S263 median correspondence. The reference selects feasible values in the range [1.1, 3]. All ease amounts remain fixed at their predicted medians. The actual prediction passed 118 of 500 whole programs.

| Absolute value shared by | Variables | Designs with merges | All gathers feasible / 114 | Full programs / 500 | Full programs / 32 new |
|---|---:|---:|---:|---:|---:|
| Ordered panel pair | 476 | 0 | 114 | 199 | 22 |
| Donor panel | 386 | 28 | 103 | 191 | 19 |
| Receiving panel | 371 | 34 | 98 | 185 | 17 |
| Connected component | 281 | 46 | 90 | 179 | 16 |
| Side with fewer panels | 315 | 46 | 90 | 179 | 16 |

The primary partition saved 161 of 476 variables (33.8%). Its feasible gather rate was 90/114 (78.9%), below the required 95%. Among the 32 newly directed designs it lost ten gather-feasible designs, above the allowed one. In 17 of the 24 losses even the previously failed gathers conflicted. In seven the conflict appeared only after restoring constraints for previously correct gathers. One design contained a conflicting group made entirely of correct requests. These conflicts quantify constraints on a common assignment. They do not mean that seven previously successful programs were lost. No originally complete program failed under the reference-selected primary intervention.

Preserving the ratios between training medians and learning one common multiplier instead would allow 173 full programs under the same primary partition, six fewer than sharing the absolute value. Even the best single-side alternative, the donor partition, lost eleven gather-feasible designs. The groupings that use fewer variables cannot substitute for ordered pairs under the registered decision rule.

## Consequence

Keep a distinct output for each ordered panel pair. Shared contextual features can still influence the outputs. A useful future comparison is whether conditioning these distinct values on local evidence improves joint numerical success against medians without hurting the existing 118 passes. S265 demonstrated joint movement under edits on selected misses. It did not license a common ratio for all incident requests.

The 199 compatible programs for ordered pairs are a reference-assisted bound under the fixed correspondence and unchanged ease values. The [earlier range calculation](branch-amount-results.md) could vary ease too and used a separate correspondence search. Neither number is an image prediction or a geometric fit.

## Reproduction

Reuse the [S264 environment](gather-response-results.md#reproduction) and [S263 archives](reader-cover-results.md#reproduction). Only saved proposals and references are read. Append `--published` to the full command when checking an existing result.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_panel_gather_groups.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_gather_sharing "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_gather_sharing "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_gather_sharing "$star" "$paired" "$refs" --full
sha256sum "$star/panel_gather_sharing"/{first,all}/done.json
```

Protocol `5fd7d118`, implementation `f2a70ba8`. First and full receipts begin with `b3c761ba43471343` and `7320c22a3ed12563`.
