# S227. A shared value for each named ruffle parameter reaches few remaining failures

[Protocol](gather-parameter-bound.md) · [Trace and checks](../experiments/structure/gather_parameter_bound.py) · [Whole designs](../reports/parameter_bound_scores.csv) · [Seam sources](../reports/parameter_bound_sources.csv) · [Decision](../reports/parameter_bound_gate.csv)

We kept the generated plans and the two role readers from [S224](paired-role-results.md). They used the same frozen numerical predictions for a given seam and donor. At evaluation we supplied the source program's parameter names to group eligible requests. A group needed a single unambiguous ruffle path with parsed coefficients and no projection flag. We did not group by observed ratio. A parameter name can appear in a calculation without being its only input.

## Which errors do the groups reach?

Of 2,592 reference gathers across all 500 images, 656 met the direct criterion and 114 also had a reconstructed program factor. Another 860 had no design parameter recorded, 617 had multiple parameters and 345 failed another eligibility condition. The last three categories remain at the original estimates in every intervention.

| Source on separated designs | Original addresses | Original misses | CE addresses | CE misses |
|---|---:|---:|---:|---:|
| Single ruffle path, direct |38|32|92|73|
| Single ruffle path, program factor |10|10|11|11|
| Unnamed |162|124|179|139|
| Several parameters |122|96|154|123|
| Other |42|40|52|47|
| Total |374|302|488|393|

These address counts require the complete directed set to be correct. The 70 eligible Original drawings and the 86 CE drawings differ. Under Original 260 of 302 misses lie outside the selected groups. Under CE this holds for 309 of 393. An unrecorded parameter does not imply that the program made no design choice.

## Complete programs under reference-assisted repairs

All policies could leave a group unchanged. Member lets the evaluator copy any one of the group's current predictions to all its members. Tied allows any one continuous ratio per group. Free allows separate values on its eligible seams. These are upper bounds for the specified interventions.

| Population | Reader | Directed | Base | Member | Tied | Free |
|---|---|---:|---:|---:|---:|---:|
| Separated, 296 |Original|70|2|2|4|6|
| Separated, 296 |CE|86|2|4|8|9|
| Newly directed under CE, 20 |CE|20|0|2|4|4|
| All 500 |Original|212|144|144|146|148|
| All 500 |CE|231|147|149|153|154|

Of 68 Original numerical misses, 64 required a change outside the named groups and two more required splitting a group. Changing a single named value sufficed on each of the other two designs. Of 84 CE misses, 77 required an outside correction and one required splitting. Five could be repaired with one value and one required several. No design failed the allowed ratio range test.

On separated designs nine of 12 Original multi-stitch groups and 26 of 27 CE groups had a common feasible amount. Neither arm reached half the missing designs. Do not train a head restricted to these labels. The missing coverage motivates checking the program calls that emitted the other requests.

## Reproduction

Use the [same server environment](sewn-spacing-replay.md) with the [role study](paired-role-replay.md) complete. The script reads only the existing validation shards in the home directory and checks the original hashes, cohort, encoded pattern and every directed declaration. It verifies the independent receiving lengths against S223 and all original and CE role outcomes against S224. All declared parameters stay in the evaluation process. It saves private summaries for the first eight and all 500 cases. The public source counts include every gather, while the error counts require the whole directed mask to be correct.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_gather_parameter_bound.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_parameter_bound "$star" "$paired" "$refs" "$HOME/sim_outputs/shards_full/shards"
python -B -m pytest -q -p no:cacheprovider tests/test_gather_parameter_bound_reports.py
```

Append `--published` to the second command after publication to reproduce the records and compare every report. The public test checks the denominator and nested outcomes against S224, the 374 previously measured reference gathers, the sources and the decision.

First eight `acf2ea41`, full `53358e9e`.
