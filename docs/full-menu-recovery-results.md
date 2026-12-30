# S338. Local choices changed without recovering a missing graph

[Design](full-menu-recovery.md) · [Scores](../reports/full_menu_scores.csv) · [Paired changes](../reports/full_menu_pairs.csv) · [Gate](../reports/full_menu_gate.csv)

Five frozen readers scored all 3,050 options, including absence. We decoded one full pattern program per arm and image. The same posteriors selected refinements for the six new decoders. The original single-reader Joint retains its own refinements. Every program compiled, and all 500 development designs contributed. These are pre-geometry comparisons. Named recovery checks original addresses and independent declarations, including the 3 mm tolerance. Graph matching permits panel renaming and includes isolated panels.

| Method | Uses outside options | Correct graphs | Signed order | Exact contour | Named programs | Graphs on unfamiliar 42 |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 0 | 347 | 336 | 211 | 77 | 8 |
| Product | 8 | 338 | 325 | 205 | 80 | 7 |
| Mixture | 5 | 338 | 326 | 207 | 79 | 8 |
| Detail | 34 | 335 | 322 | 203 | 79 | 8 |
| Count | 37 | 334 | 320 | 203 | 80 | 7 |
| Restricted | 0 | 336 | 324 | 204 | 80 | 7 |
| Typed | 42 | 334 | 319 | 203 | 79 | 7 |

Against Joint, Count gained seven graphs and lost 20 (−2.60 percentage points, 95% contour interval −4.74 to −0.61). It gained seven named programs and lost four (+0.60 points, −0.69 to +1.91). Compared to Restricted with identical utility, opening the vocabulary gained one graph and lost three. No named pass changed between those two arms.

Count used 97 choices outside the five-reader menu across 37 garments. Of the 116 prior misses it did so on 18, using 59 such choices. None of the full-menu decoders recovered any of the 116 graphs. This rules out a simple explanation based solely on access to extra options under the tested scores. It does not rule out other training signals. Hold the existing geometry model and [measure anonymous assignment costs](anonymous-score-gaps.md).

## Reproduction

Use the private environment and frozen fits of [S336](graph-confidence-results.md#reproduction), with S337 available. Generation revision 3c06753a and grading revision 18f4207b. The complete receipts start with b602dff5 and 60cf4328. Use the last two commands after publishing the tables.

```bash
python -m pytest -q --tb=short -p no:cacheprovider tests/test_full_menu_draw.py
python -m experiments.structure.full_menu_draw "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features"
python -m experiments.structure.full_menu_draw "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --published
python -m experiments.structure.full_menu_draw "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --full
python -m experiments.structure.full_menu_grade "$star" "$paired" "$refs" "$(sha256sum "$star/full_menu_draw/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.full_menu_grade "$star" "$paired" "$refs" "$(sha256sum "$star/full_menu_draw/all/done.json"|cut -d' ' -f1)" --published
python -m experiments.structure.full_menu_grade "$star" "$paired" "$refs" "$(sha256sum "$star/full_menu_draw/all/done.json"|cut -d' ' -f1)" --full
python -m experiments.structure.full_menu_draw "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --full --published
python -m experiments.structure.full_menu_grade "$star" "$paired" "$refs" "$(sha256sum "$star/full_menu_draw/all/done.json"|cut -d' ' -f1)" --full --published
```
