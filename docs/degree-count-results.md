# S303. Does a count distribution improve image planning?

[Registration](degree-count-loss.md) · [Scores](../reports/degree_count_scores.csv) · [Paired changes](../reports/degree_count_pairs.csv) · [Shared misses](../reports/degree_count_missing.csv) · [Decision](../reports/degree_count_gate.csv)

All fits used 2,035,164 parameters. The pilot and full training sets supplied 3,971 and 301,662 stitches. The maximum threshold was 30. Height reproduced its archived choices and scores. All 500 images produced valid plans per fit. The table counts exact agreements with the reference at each stage. The last two columns use the nested 42 unfamiliar multigraphs.

| Model | Stitch total | Multigraph | Signed order | Discrete contour | Named instructions | New graph | New signed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Height | 340 | 331 | 323 | 195 | 77 | 8 | 6 |
| Incident | 345 | 338 | 325 | 200 | 81 | 8 | 8 |
| Slot | 354 | 340 | 330 | 203 | 79 | 7 | 7 |
| Mean | 351 | 340 | 327 | 202 | 81 | 5 | 4 |
| Count | 349 | 337 | 317 | 192 | 82 | 6 | 5 |

In the primary comparison Count gained two graphs and lost three relative to Slot on the 42 (−2.38 percentage points, paired 95% interval −11.90 to +7.14). Slot gained 28 and lost 19 against Height overall (+1.80 points, −0.99 to +4.64). Neither comparison establishes an advantage. There were no complete named instruction matches on the 42. Discrete matches alone say little about the accuracy of the final drawing.

The four S289 methods all missed the stitch total on 30 of the 42. Slot and Mean each recovered three totals, yielding one and two correct graphs respectively. Each recovered one signed order. Count recovered no totals there. No registered drawing trigger fired. Check which graphs appear in any autonomous proposal before investing in a new scoring rule.

| Private receipt | First | Full |
|---|---|---|
| degree_count_fit | 61a3fe5abac6 | 644c47edf04e |
| degree_count_plans | d607e74db1cf | e3881164dfc6 |
| degree_count_grade | d6d3f54af3ec | 3b65dbdd7c2d |

## Reproduction

Use the [same environment as S286](incident-replay.md) with S243 Height and the S286 comparison archives in place. Use one CPU thread, no GPU and PYTHONHASHSEED=264 in a fresh destination with the upstream archives. Training code at 461bc92a, predictions and grades at ce698cfc. To verify an existing complete prediction or grade, add `--published` to its full call. The first eight are sealed before expansion. Case files and checkpoints stay private.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider --tb=short tests/test_degree_count_loss.py tests/test_incident.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_degree_counts "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_degree_counts "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
sha256sum "$star"/degree_count_fit/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_degree_counts "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/degree_count_fit/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_degree_counts "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/degree_count_fit/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_degree_counts "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/degree_count_fit/all/done.json" |cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_degree_counts "$star" "$paired" "$refs" "$(sha256sum "$star/degree_count_plans/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_degree_counts "$star" "$paired" "$refs" "$(sha256sum "$star/degree_count_plans/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_degree_counts "$star" "$paired" "$refs" "$(sha256sum "$star/degree_count_plans/all/done.json" |cut -d' ' -f1)" --full
```
