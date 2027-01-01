# S459. Correct operation types often exist in the menu, but the amounts do not

[Protocol](transition-vocabulary.md) · [Matcher](../experiments/structure/transition_vocabulary.py) · [All groups and readers](../reports/transition_vocabulary.csv) · [Original predictions](transition-instructions-results.md)

Of the nine unfamiliar designs with a compatible signed sewing order, **seven admit all operation types and directed sides** when the reference chooses a trained command vector for each selected bundle. With the model's actual choices, none of the nine passes the type check. Even the reference choice recovers just one full program with amounts. Requiring agreement on the intervening free edges removes that last success.

## What the evaluator may change

Each local structural choice binds two panel names and a list of paired edge addresses with orientation. The generator has a finite list of typed alternatives for that choice. Each alternative describes all its stitches and uses the numerical medians computed for that vector during training. Selecting the best type for each seam independently could construct an unavailable vector. We instead keep each vector intact, including on self joins.

For a particular correspondence between two connected components, take the weakest agreement among the seams of each vector and then the best vector for its bundle. The weakest bundle gives the score of that correspondence. Each bundle lies in one component because panels are connected by their own cyclic successors and each stitch joins its two ends. We can therefore maximize over mappings for each component pair and solve a bottleneck assignment of components. All seams share that assignment. Restricting choices to the actual prediction and separately to the modal vector reproduced [S458](transition-instructions-results.md) for every design and resolution.

## Reference-assisted support

| Candidate list | Resolution | Order and flips | All types | Directed sides | Amounts within 3 mm |
|---|---|---:|---:|---:|---:|
| Height, 500 | Sewn | 323 | 317 | 309 | 131 |
| Height plus Whole, 500 | Sewn | 359 | 352 | 343 | 141 |
| Additional graph matches, 44 | Sewn | 36 | 35 | 34 | 10 |
| Height plus Whole, 111 unfamiliar contours | Sewn | 41 | 38 | 37 | 7 |
| Height plus Whole, 42 unfamiliar graphs | Sewn | 9 | 7 | 7 | 1 |
| Height plus Whole, 42 unfamiliar graphs | Exact | 5 | 3 | 3 | 0 |

On all 500 designs at sewn resolution, the model's own choices covered 226 complete type sets and 125 full programs in the Whole pool. Allowing the reference to choose from the same menus increases type coverage by 126, yet full programs increase by only 16. On the 42, six of the seven with a feasible directed program fail at the numerical step. The analysis cannot distinguish values lost to median compression from values absent in training, or eliminate the effect of the chosen addresses. It says nothing about whether an image determines a particular amount.

The registered criterion for continuing with a classifier on these fixed entries fails. The next comparison should preserve the bundle, mapping rules and command types while substituting the observed training vectors of numerical parameters for the median. Only if these offer meaningful support is learning to choose among them warranted. The [S433 observed vector study](rank-observed-vectors-results.md) already compares this relaxation with a larger space of free-edge layouts. Reuse those training vectors and isolate the newly recovered Whole plans before considering any new fit.

## Reproduction

Use the [S450 environment and run_stage](repeated-presence-results.md#reproduction), the [S458 records](transition-instructions-results.md#reproduction) and the original regional training vocabulary.

```bash
run_stage experiments.structure.transition_vocabulary "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_transition_vocabulary.py tests/test_transition_vocabulary_tables.py
```

Protocol 6d8941aa, implementation 9c4783a6 and aggregate checks 939e3f97. Full receipt `01276fc546221adb6241ae38ff6992136ab49195861dcc123006add7e1178204`.
