# S257. Extra sources recover the baseline but leave its errors

[Protocol](wide-source.md) · [Image predictions](../experiments/structure/predict_wide_source.py) · [Grading](../experiments/structure/grade_wide_source.py) · [Paired changes](../reports/wide_source_pairs.csv) · [Decision](../reports/wide_source_gate.csv)

All models used the same image scores. Greedy64 selects sources for newly covered options. Top64 ranks each source independently. Their first four selections matched the [short lists](source-selection-results.md) on all 500 development images. All proposals compiled. Signed requires the correct cyclic seam order and flips up to renaming. Directed adds every operation type and donor. Full also checks the median amounts at 3 mm. [Full table](../reports/wide_source_scores.csv).

| Images | Source policy | Both counts | Signed | Directed | Full |
|---|---|---:|---:|---:|---:|
| 500 | Height | 340 | 323 | 201 | 119 |
| | Greedy4 | 338 | 321 | 200 | 118 |
| | Greedy64 | 340 | 323 | 201 | 119 |
| | Top4 | 336 | 319 | 213 | 119 |
| | Top64 | 342 | 327 | 203 | 119 |
| New graphs 42 | Height | 8 | 6 | 0 | 0 |
| | Greedy4 | 6 | 4 | 0 | 0 |
| | Greedy64 | 8 | 6 | 0 | 0 |
| | Top4 | 6 | 3 | 0 | 0 |
| | Top64 | 8 | 6 | 0 | 0 |

Greedy64 changed no individual pass on signed, directed or full relative to Height. Their plans can differ, as the predicted seam totals of 14,016 and 14,004 show. Greedy64 gained eight signed orders and lost six against Greedy4, a difference of 0.4 percentage points with a descriptive 95% contour bootstrap interval of −1.07 to 1.89. Both 64-row policies reached 122 full programs by [copying amounts](../reports/wide_source_copies.csv), with nine gains and six losses relative to their own medians. No new graph passed with either choice.

## Two separate selection failures

1. **Layout.** The earlier [reference audit](../reports/source_list_depth.csv) found 24 new graphs with a compatible named program in Greedy64 when the reference could adjust amounts. In autonomous decoding [nine first missed panel count, nine more missed stitch count, two missed signed order and four missed operation type](../reports/wide_source_losses.csv). No design reached an amount-only failure.
2. **Instructions.** We fixed all named panel masks, partners and flips on the 34 supported layouts. We scored compatible storage orders by the log of their summed exponential scores and then chose the strongest available refinement. Every plan was recompiled and checked without renaming. Of [28 with all required directed roles available](../reports/wide_source_forced.csv), just three recovered every type and side. Two had an available median solution and neither was selected. The [1,445 seams on these 28 designs](../reports/wide_source_confusion.csv) had 134 type errors. Of 55 ease requests, 27 became gathers, three became equality and 25 retained ease. In the reverse direction 32 of 339 gathers became ease.

The registered gate failed. We stop expanding the lists and withhold geometric claims. The forced comparison exposes a second failure even after supplying the missing structure. The extent to which multiple errors arise together within one sewing instruction is still open.

## Reproduction

Follow the [S256 replay](source-selection-results.md#reproduction). Keep its frozen prediction, score and depth receipts in the same private directory. Run generation before grading. To verify an already sealed full study add `--published` to each `--full` line.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_wide_source "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_wide_source "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_wide_source "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_wide_source "$data" "$star" "$paired" "$refs" "$(sha256sum "$star/wide_source/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_wide_source "$data" "$star" "$paired" "$refs" "$(sha256sum "$star/wide_source/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_wide_source "$data" "$star" "$paired" "$refs" "$(sha256sum "$star/wide_source/all/done.json"|cut -d' ' -f1)" --full
```

Protocol `d30dc0ba`, generation `0d47be8d`, grading `cb8d025b`. Full receipts start with `2b0cc3357e7b27b6` and `663a3b8aca0bb0cf`. The public tables contain aggregate scores. Recompiled programs and image scores stay with the validation data.
