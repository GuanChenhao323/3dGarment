# S90. Learning where to look improved familiar connections only

The [regional planner](regional-panels.md) recovered 333 first multigraphs versus 328 with global evidence on 500 development images. Both matched exactly the same two targets among 42 unfamiliar graphs. Pooling all four aligned methods and all four predictions per image could recover only three of those graphs. **Change the proposal mechanism.** None of the regional readers qualifies for coordinate testing.

## Keeping all local panel options

All five conditions searched the full vocabulary of 3,318 untyped local options, with reciprocal stitch identities, no image-generated anchor and no limit on retained states per slot. The first four named cyclic layouts can share a graph. The reader of operation type, direction and amount was frozen. All searches returned four candidates within the node budget. Old/Old and Pair/Pair are archived context with smaller, image-selected candidate banks and different objectives.

| Reader | First graph / 500 | First boundary | First direction | First numerical | First graph / 42 | Graph within four / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Global | 328 | 188 | 134 | 75 | 2 | 3 |
| Shared | 329 | 191 | 134 | 73 | 2 | 2 |
| Random | 333 | 192 | 138 | 75 | 2 | 3 |
| Group | 333 | 191 | 136 | 75 | 2 | 3 |
| Shift | 7 | 5 | 3 | 2 | 0 | 0 |
| Old/Old | 315 | 187 | 138 | 75 | 4 | 5 |
| Pair/Pair | 328 | 189 | 135 | 76 | 3 | 4 |

Group recovered 14 first graphs and lost nine against Global, a net +1.00 percentage point change with a descriptive 95% interval of −0.83 to +2.96 over 325 reference groups. Its exact discrete boundary count rose by three, with 11 gains and eight losses. Among the 111 unfamiliar contours the first graph count rose from 32 to 36 but exact boundaries stayed at six. The 42 unfamiliar multigraphs are defined by training exposure, not by source-library membership.

## Did the fit use the regional channels?

The 4,096 calibration examples formed 1,096 groups under two levels of anonymous neighborhood refinement. Fold sizes were 1,366, 1,365 and 1,365. The Group weights averaged 12.0% global, 29.6% upper and 58.4% lower across 75 slots. On the graph-disjoint calibration folds the mean squared class-vector error per slot was 0.121642 for Group and 0.127554 for Global. These are the scores used to fit the mixture. The separate development results show no unfamiliar-graph advantage from this training split. Random achieved the same overall first graph count.

[Scores](../reports/regional_panels.csv) · [Paired changes](../reports/regional_panels_pairs.csv) · [Calibration](../reports/regional_panels_fit.csv) · [Aligned upper bounds](../reports/regional_panels_union.csv) · [Decision](../reports/regional_panels_gate.csv)

## Reproduction

Use the [S85 environment and address archive](bank-readout-results.md#reproduction). A fresh prediction without `--published` runs the 128-image training check before the full fit. Grade with `--first` and again without flags. The prediction receipts include fit.json alongside each set of case files. For a full replay use

```bash
"${cpu[@]}" "$s/predict_regional_panels.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_regional_panels.py" "$ft" "$star" "$paired" "$refs" --published
```
