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
