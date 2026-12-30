# S304. What prevents recovery with seven image plans?

[Protocol](degree-selection.md) · [Selectors](../reports/degree_selection_scores.csv) · [Changes](../reports/degree_selection_pairs.csv) · [Earlier count errors](../reports/degree_selection_missing.csv) · [Choices](../reports/degree_selection_choices.csv) · [Partition](../reports/degree_selection_errors.csv)

On the 42 unfamiliar panel graphs, 26 designs had no proposal with the correct number of stitches. Two more had the right total available but lacked the reference graph. Joint missed eight available graphs and recovered six. The same 42 had 188 distinct per-image sets of mask and link decisions when summed across images. Only one image received identical decisions from all seven models. Diversity of local decisions did not ensure coverage of the target.

| Selector | Graph /500 | Signed /500 | Named /500 | Graph /111 | Graph /42 | Signed /42 | Named /42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Structure | 341 | 331 | 82 | 38 | 6 | 6 | 0 |
| Joint | 337 | 328 | 82 | 39 | 6 | 6 | 0 |
| Profile | 332 | 324 | 77 | 39 | 7 | 6 | 0 |
| Any of seven, separately per column | 400 | 386 | 98 | 56 | 14 | 12 | 0 |

Joint changed three choices against Structure on the 42 with no changes in graph correctness. The zero paired interval reflects identical observed binary outcomes. The sample cannot establish equivalence. Across 500 images Joint gained two graphs and lost six (−0.80 percentage points, paired 95% interval −1.97 to +0.21). All three missed the drawing threshold. Frequency of selection favors earlier models on ties. The ceiling cannot be achieved by consulting grades at inference.

Of the 30 previous shared count errors, the three additional planners supplied four correct counts and two graphs. Neither Structure nor Joint recovered any of these four counts. The overall seven-plan graph ceiling of 14 on the 42 is below the [earlier diagnostic union of two different banks](novel-counts-results.md) at 22. The budgets differ. The seven proposals place a limit on this selector comparison only.

## Decision

Prioritize generating different combinations of locally compatible seams. Repeating a [different total per candidate](count-frontier-results.md) risks discarding alternatives at the same count. [SewFusion](https://arxiv.org/html/2609.23548v1) trains its geometry branch with generated topology. That strategy could help downstream drawing, but changing coordinates under a fixed stitch set cannot recover the missing graphs. [Multi-Part Sewing Pattern Generation](https://arxiv.org/abs/2612.24894) conditions individual parts on a part name. Here no such name is available at inference. A useful next comparison would generate local changes from the image proposals themselves and enforce complete edge coverage at their interfaces.

## Reproduction

Run after [S303](degree-count-results.md#reproduction). At 3ef138b8 the first and full choice receipts start with 3ca44d6f8ef1 and b7a79253145e. At 03f41e56 the grade receipts start with cd25280e4738 and c271f9c3b8b9. Keep the private ordinal and all source digests when joining the independent archives. Add `--published` to each full invocation for read-only replay.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_degree_selection.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.select_degree_plans "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.select_degree_plans "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.select_degree_plans "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_degree_selection "$star" "$(sha256sum "$star/degree_selection/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_degree_selection "$star" "$(sha256sum "$star/degree_selection/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_degree_selection "$star" "$(sha256sum "$star/degree_selection/all/done.json" |cut -d' ' -f1)" --full
```
