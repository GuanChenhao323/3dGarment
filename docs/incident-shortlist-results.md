# S485. Image and layout retrieval at fixed numerical budgets

[Protocol](incident-shortlist.md) · [Implementation](../experiments/structure/incident_shortlist.py) · [Counts](../reports/incident_shortlist_scores.csv) · [Paired differences](../reports/incident_shortlist_pairs.csv)

Using the 10,000 training designs, retrieve up to k distinct observed vectors per predicted ordered code, without median augmentation. Shift rotates the relevant query by 250 validation positions. The generated operand graph and code decisions stay fixed. For k above one, the evaluator uses the answers to find a vector for each bundle under one signed sewn correspondence. A shortlist hit measures availability and is not a model prediction. The counts include every one of the 500 inputs.

| Query | Pair k=1 | k=8 | k=32 | Incident k=1 | k=8 | k=32 |
|---|---:|---:|---:|---:|---:|---:|
| Image | 112 | 136 | 170 | 113 | 139 | 173 |
| Image shift | 109 | 127 | 159 | 109 | 128 | 163 |
| Layout | 114 | 138 | 167 | 114 | 140 | 168 |
| Layout shift | 110 | 129 | 165 | 110 | 131 | 168 |

Pair image at eight recovered 15 and lost six against its shift (+1.80 percentage points, 95% interval 0 to +3.57). Layout recovered 17 and lost eight (0 to +3.55). Both lower endpoints equal zero across 10,000 resamples of 325 contour groups. Neither comparison passed the positive lower bound criterion. Incident image at eight gained 17 and lost six (+2.20 points, +0.40 to +4.03). This secondary comparison and the larger Pair image budget are exploratory. We retain the training-only choice of Pair.

Among the 14 new Pair directions, image retrieved solutions for zero, zero and five at budgets 1, 8 and 32. Layout retrieved zero, three and seven. The corresponding counts for the 17 Incident cases were zero, two and seven for image and zero, four and seven for layout. Neither matched query covered any of the 42 unfamiliar graphs even at 32. One Incident case was covered with the shifted image at 32. Neither the magnitude of the aggregate shift effect nor larger candidate sets establish reliable numerical selection on unfamiliar structures.

We deferred a learned image reranker. A useful next check is whether the retrieved examples with the right code represent the same panel contact. A code fixes the operation sequence and its directions but can pool very different panels and receiving lengths. Compare contact-matched retrieval to an equal-budget control, keeping the original image and the prediction-time evidence identical. A failure on this test would favor investigating missing numerical information over additional neighbor rankings.

## Reproduction

Use the [S484 environment](incident-witness-results.md#reproduction) with the [S428 input variables](band-degree-coverage-results.md#reproduction) and [regional feature locations](regional-programs-results.md#reproduction). The initial attempt at 07bf7b64 compared the fit identifier to the digest of a different file and stopped before case processing. The corrected implementation verifies each against its original source. The shifted plans are read from the existing validated Height archive, including in the eight-case pilot.

```bash
run_stage experiments.structure.incident_shortlist "$ROOT" "$PAIRED" "$REFS" "$DATA" "$FT" "$TOWER" "$CELLS"
python -B -m pytest -q -p no:cacheprovider tests/test_incident_shortlist*.py
```

Protocol 53f6c610, corrected audit 4eaf925e, checked tables ff061a18. Full receipt `e3a45d8db480729e7bb9e3e324c42440835ca811b049f417d11ea7543b8b6fd7`.
