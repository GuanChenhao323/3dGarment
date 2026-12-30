# S334. The common ratio helps a few designs without establishing a visual advantage

[Plan](design-gather-actions.md) · [Scores](../reports/design_action_scores.csv) · [Paired changes](../reports/design_action_pairs.csv) · [Decision](../reports/design_action_gate.csv)

Of 6,488 active training designs, 160 accepted their original group medians and 2,144 accepted at least one common grid value. Both worked on 139 designs. Neither worked on 4,323. All contributed to training. These labels cover the variable gathers only. The zero-image model sees the selected group indicators, which at inference come from an image-dependent plan.

| Generated action | Kept by choice out of 301 | Correct gathers | Full programs out of 500 | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Original medians | n/a | 228 | 99 | 0 | 0 |
| Independent visual groups | n/a | 304 | 96 | 1 | 4 |
| Forced common | 0 | 270 | 99 | 4 | 4 |
| Layout only | 8 | 284 | 102 | 5 | 2 |
| Shifted direct image | 7 | 251 | 100 | 3 | 2 |
| Aligned direct image | 14 | 274 | 101 | 4 | 2 |

Against the original program, aligned improved by 0.40 percentage points (95% contour interval −0.39 to +1.24). Against independent visual groups the gain was five with no losses. Against layout alone it gained two and lost three. The primary gate failed. On unfamiliar contours aligned reached 6/111, up from five. It still scored 0/42 on unfamiliar graphs. All comparisons reuse AA initial associations. No new coordinates were drawn. Stop varying this fixed image representation for amounts and return to the 307 incomplete transfers.

## Reproduction

Use the private inputs and environment of [S330](shared-gather-intervals-results.md#reproduction). Retain its fit, draw and grade archives. The new stages are ordered below. Verify the full archives again with `--full --published` on prediction and grading after publishing the aggregates.

```bash
python -m experiments.structure.gather_hit_location "$star" "$paired" "$refs"
python -m experiments.structure.gather_hit_location "$star" "$paired" "$refs" --published
python -m experiments.structure.gather_hit_location "$star" "$paired" "$refs" --full
python -m experiments.structure.gather_hit_location "$star" "$paired" "$refs" --full --published
python -m experiments.structure.train_design_actions "$star" --first
python -m experiments.structure.train_design_actions "$star"
python -m pytest -p no:cacheprovider -q --tb=short tests/test_design_actions.py
python -m experiments.structure.predict_design_actions "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/design_action_fit/all/done.json"|cut -d" " -f1)"
python -m experiments.structure.predict_design_actions "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/design_action_fit/all/done.json"|cut -d" " -f1)" --published
python -m experiments.structure.predict_design_actions "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/design_action_fit/all/done.json"|cut -d" " -f1)" --full
python -m experiments.structure.grade_design_actions "$star" "$paired" "$refs" "$(sha256sum "$star/design_action_draw/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.grade_design_actions "$star" "$paired" "$refs" "$(sha256sum "$star/design_action_draw/all/done.json"|cut -d' ' -f1)" --published
python -m experiments.structure.grade_design_actions "$star" "$paired" "$refs" "$(sha256sum "$star/design_action_draw/all/done.json"|cut -d' ' -f1)" --full
```
