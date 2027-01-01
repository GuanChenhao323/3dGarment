# S478. Using the predicted layout to read commands

[Protocol](layout-reader.md) · [Implementation](../experiments/structure/layout_reader.py) · [All results](../reports/layout_reader_scores.csv) · [Paired comparisons](../reports/layout_reader_pairs.csv) · [Gains by failure stage](../reports/layout_reader_paths.csv) · [Decision](../reports/layout_reader_gate.csv)

## Image-only inputs

Start with the 500 autonomous Height plans and their own predicted panel masks, stitch pairs and flip flags. Rank the 10,000 training designs by Jaccard similarity of the sets of active structural options. Label uses a smoothed ratio of local to global label frequencies at the given address to adjust the original image probabilities. Amount uses the structural ranking to vote for vectors under the S461 tolerance rule. Because vector success probability enters the final choice of code, Amount can also change the selected label. The combined reader (Both) uses the frequency adjustment and the structural vote. Permuted shuffles training layout rows before these two operations. All policies keep the same predicted layouts, candidate inventories and independently checked assignments. The assisted inputs in [S476](reflection-information-results.md) are absent throughout.

| Reader | Type | Direction | Full sewn | Full exact | Full named |
|---|---:|---:|---:|---:|---:|
| Height | 211 | 201 | 119 | 78 | 77 |
| Shared image neighbors | 214 | 198 | 119 | 79 | 78 |
| Label | 213 | 200 | 120 | 79 | 78 |
| Amount | 215 | 199 | 127 | 84 | 83 |
| Both | 215 | 199 | 127 | 85 | 84 |
| Permuted | 215 | 199 | 117 | 75 | 74 |

The primary Both intervention changed 2,865 commands on 358 designs including 459 changes of operation or donor. Numerical gains concentrate in the vector scoring intervention. Against Amount alone, Both gained one full sewn program and lost one. The label frequency adjustment by itself added one net success against Shared.

## Gains, losses and stopping rule

| Both against | Gained | Lost | Difference in full sewn success, percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Height | 12 | 4 | +1.60 | +0.19 to +3.09 |
| Shared | 11 | 3 | +1.60 | 0 to +3.21 |
| Permuted | 13 | 3 | +2.00 | 0 to +4.14 |
| Amount | 1 | 1 | 0 | −0.59 to +0.58 |

Among the 12 new passes over Height, four formerly failed at type or direction and eight already had the correct directions but missed the numerical tolerance. All four losses retained correct directions. Looking at direction alone, ten designs improved and twelve regressed. Under exact matching, seven complete numerical programs were gained with no losses. Intervals resample 325 contour groups on a repeatedly used development set. The computed intervals do not account for the choice of experiment after earlier studies.

None of the 111 unfamiliar contours gained or lost a full sewn program against Height. All six readers passed five. None matched the operation types on the six correct orders among the 42 unfamiliar graphs, despite [five complete witnesses in the candidate set](reflection-support-results.md). The aggregate advantage failed the direction and unfamiliar-graph criteria. We therefore stopped before drawing or geometric projection. The next comparison should focus on interactions between specific connected seam groups. Reweighting a whole example can favor familiar combinations and assigns the same neighborhood to every part.

## Reproduction

Use the [S475 environment](reflection-decoder-results.md#reproduction), the frozen [S461 predictions](bundle-success-results.md) and their private training bank. Each stage verifies the eight-design pilot and the full 500 by replay. Keep all per-design records on the research server.

```bash
DRAW=a5f997aef7b80ef16a7b4d7486660bd067a40c8cd0ce8c37f0ed192247ca5e26
run_stage experiments.structure.layout_reader "$ROOT" "$PAIRED" "$DATA"
run_stage experiments.structure.grade_layout_reader "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_layout_reader*.py
```

Protocol e9ef5841, prediction 53c3d3be, evaluation 402ddd0f, checked aggregates 69efcd0e. Full evaluation receipt `af94de828173a0e67729f17bab6891d11c3751634c592c8f83c27e04175294d6`.
