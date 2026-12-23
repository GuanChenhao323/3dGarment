# S93. Which sewing instructions can a perfect layout search recover?

[Protocol](full-readout.md) · [Counts](../reports/full_readout.csv) · [Paired changes](../reports/full_readout_pairs.csv) · [Exclusive outcomes](../reports/full_readout_attribution.csv)

On the 42 images whose anonymous graph never occurred in training, **only one complete numerical program is possible with the current command reader**, even if a search can consult the reference and use every one of the 3,318 panel states. It can reproduce 38 discrete boundaries. Only five admit the correct operation kind at every seam, and those five also admit the correct direction. Most of the loss occurs when choosing equality, ease or gathering. Allowing all training-supported directed operations at each address makes all 38 structurally representable cases feasible through direction. The original reader therefore misses choices present in the training support.

## Reference-assisted bounds

Every count requires one coherent witness for the entire design at that level. The witness may change across columns. Availability in S92 takes the union of all aligned lists and never combines their pieces. Full uses the same image reader but lets a reference-assisted search choose a layout from the full local vocabulary. Values changes the numerical request within its training support for the predicted role. Roles allows a different supported directed operation and uses its median. Both allows both changes. Numerical acceptance uses the S85 receiver test at 3 mm. Each intervention can consult the reference.

| Cohort | Layout | Kind | Direction | Fixed numerical | Values | Roles with median | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full, 500 | 486 | 298 | 272 | 130 | 272 | 162 | 477 |
| Unfamiliar boundary, 111 | 97 | 23 | 22 | 7 | 22 | 14 | 90 |
| Unfamiliar graph, 42 | 38 | 5 | 5 | 1 | 5 | 3 | 35 |

Every S82 layout flag was reproduced, all positive S85 restricted witnesses remained feasible, and no generated S92 success exceeded the corresponding bound. All searches resolved. Across 500, the S92 union had 318 complete layouts, 203 correct directed programs and 104 numerical matches. Full search raised the last count by 26, or 5.20 percentage points with a descriptive group bootstrap interval of 3.01 to 7.83. On the 42 unfamiliar graphs the corresponding three counts in the lists were seven, two and zero. Expanding from the restricted S85 banks to every panel state added no numerical opportunity on this subset.

## Why a better type predictor alone is insufficient

Of the 42 unfamiliar cases, four lack a layout and one already admits complete numerical recovery. Four additional cases need a change to amounts alone, two need a role change with its associated median, 28 need both relaxations and three remain outside the tested joint support. There is no case where either change would independently suffice. These are design-level feasibility results. They do not identify which individual seams caused the failure or prove ambiguity in an image.

The registered decision prioritizes operation prediction. The next comparison should hold every generated layout fixed and let the reader see where a seam lies relative to adjacent seams and free edges on both panels. Score kind separately from direction, retain the original per-address reader as control and test whether values still limit the corrected designs. [S86](partial-vote-results.md) already found that voting over partially matching programs can damage direction, so those losses need explicit tracking. Neither these upper bounds nor the discrete matches establish coordinate fidelity, seam feasibility after solving or physical performance.

## Reproduction

Use the [S92 setup](split-assembly-results.md#reproduction) plus the S82 and S85 grade archives. A new run uses `--first` and then no flags. Replay with

```bash
"${cpu[@]}" "$s/full_readout.py" "$ft" "$star" "$paired" "$refs" --published
```
