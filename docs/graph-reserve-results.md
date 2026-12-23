# S91. Four different graphs can crowd out correct boundaries

[Protocol](graph-reserve.md) · [Counts](../reports/graph_reserve.csv) · [Paired changes](../reports/graph_reserve_pairs.csv) · [Expanded search](../reports/graph_reserve_pool.csv) · [Decision](../reports/graph_reserve_gate.csv)

The same 500 images each received four predictions under each policy. Every aligned policy retained the exact same first prediction, with 328 correct multigraphs, 188 correct discrete boundaries and 75 complete numerical programs. In the 42 unfamiliar graphs these first-choice counts were two, one and zero. The changes below concern availability within a list. No autonomous selector was given the correct answer.

![Diversity and target coverage at four proposals](../paper/graph_reserve.svg)

## A tradeoff before coordinates

Cyclic is the original [S90 Global](regional-panels-results.md) search. Named keeps different named multigraphs. Anonymous ignores slot names when determining whether a graph is new to the list. Reserve retains the first graph and makes room for at least two graphs absent from training. All 500 lists met that quota. No method knew whether its target was familiar. Independent reconstruction from training geometry confirmed 1,814 anonymous multigraphs in the 10,000 training inputs. The named representation distinguished 2,357.

On the 42 unfamiliar targets, Reserve gained five correct graphs and lost none compared with Cyclic. The change was +11.90 percentage points with a descriptive 95% interval from +2.38 to +21.43. It recovered six complete discrete boundaries, two correct directed programs and no complete numerical program. With the image shifted, the same procedure recovered zero unfamiliar graphs. These targets belong to the training source's design distribution and do not establish coverage outside the component library.

Across all 500 designs, Reserve added 26 graph hits and lost one, but added 18 exact boundaries and lost 36. The net change in boundary coverage was −3.60 points with interval −6.73 to −0.43 based on 325 reference groups. A boundary requires the correct cyclic arrangement of stitches and free edges under one consistent mapping. Even keeping every candidate graph different cannot protect those details. The anonymous policy without a quota covered 377 graphs versus 342 for Cyclic, yet recovered 220 exact boundaries versus 232. Numerical programs in the four lists fell from 85 to 76 with Anonymous and to 75 with Reserve. Neither method passed the decision rule.

## Beyond the returned four

All 500 runs enumerated 32 named graphs without hitting the search limit. The search generated 16,000 graphs over these images. Summing the within-image counts after ignoring names gives 11,263. On unfamiliar targets 960 of 1,078 distinct proposals were themselves unfamiliar, yet only 17 of 42 inputs had a correct graph anywhere in the 32. Seven were present by rank four, three first appeared at ranks 5–8, three at 9–16 and four at 17–32. A selector restricted to this pool cannot recover the other 25. This is a finite search result for one objective. Larger rank budgets or other scoring functions are not covered. We stop rearranging the same pool.

## Reproduction

Start with the [S90 setup](regional-panels-results.md#reproduction). Prediction reproduces the leading S90 Global objective and commands. Grading rebuilds each pool and compares the novelty test with an independent multigraph representation preserving loops, isolated panels and repeated edges. For a new run omit `--published` during prediction and grade with `--first` followed by grading without flags. Replay and draw the public figure with

```bash
"${cpu[@]}" "$s/predict_graph_reserve.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_graph_reserve.py" "$ft" "$star" "$paired" "$refs" --published
python -B -m experiments.structure.plot_graph_reserve
```

## What changed on the same designs?

This [post hoc audit](../reports/graph_reserve_changes.csv) tracks transitions between consecutive checks, comparing each graph policy to Cyclic on the same inputs. Rows with event *kept* mean both lists contain a match at the specified stage. The last four columns split those cases by what happens at the next stage. Each input contributes once per transition. Matching a directed program already requires an exact boundary, which in turn requires a correct graph.

| Transition for Reserve against Cyclic | Newly covered | Previously covered but lost |
|---|---:|---:|
| Multigraph | 26 | 1 |
| Whole boundary | 18 | 36 |
| Operation types and directions | 7 | 22 |
| Full numerical agreement | 0 | 10 |

All 18 new boundary matches came from the 26 graph gains. Seven of these 18 gained a direction match and none gained a full numerical program. On the 42 unfamiliar graphs the corresponding sequence was five, four, one and zero. In the other direction, **35 of the 36 lost boundaries were on designs where both lists still contained a correct graph**. The remaining design lost the graph too. All 22 lost direction matches coincided with lost boundaries, and all ten lost numerical matches coincided with lost directions.

The paired changes point to two different problems. On missed graphs, many targets are absent even among 32 ranked options. On correctly connected panels, keeping one high-scoring boundary per graph can remove useful alternatives for choosing the stitched edges. A follow-up should distinguish these sources explicitly.

The audit uses only sealed grades. For a fresh audit run with `--first` and then with no flag. Replay using

```bash
"${cpu[@]}" "$s/audit_graph_reserve.py" "$ft" "$star" "$paired" "$refs" --published
```
