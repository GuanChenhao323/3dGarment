# S483. Separate effects of direction and amount choice

[Protocol](incident-amounts.md) · [Prediction](../experiments/structure/incident_amounts.py) · [Evaluation](../experiments/structure/grade_incident_amounts.py) · [Scores](../reports/incident_amounts_scores.csv) · [Transitions](../reports/incident_amounts_paths.csv) · [Paired intervals](../reports/incident_amounts_pairs.csv) · [Decision](../reports/incident_amounts_gate.csv)

The image-only Height plans supplied the same operands for all 12 policies. We froze four label choices including fixed versus variable gather codes. In particular, Both keeps its earlier S478 choice, which used vote information at selection time. We then changed the numerical value without reranking those labels. Five intersections reproduced all previous decisions. All numerical policies for a label agreed on operation and donor per stitch.

| Frozen labels | All directions | Median pass | Image vote pass | Layout vote pass | Layout pass including free edges |
|---|---:|---:|---:|---:|---:|
| Height | 201 | 119 | 118 | 124 | 83 |
| Pair Mix | 210 | 118 | 117 | 122 | 82 |
| Incident Mix | 213 | 118 | 117 | 123 | 83 |
| Both | 199 | 123 | 122 | 127 | 85 |

Counts are out of 500. The first four measurements use signed sewn order. Pair with Layout gained eight numerical passes and lost five against Height with Median (+0.60 percentage points, paired 95% interval −0.69 to +1.83). Against Both with Layout it gained none and lost five (−1.00 points, −1.94 to −0.21). The intervals resample 325 contour groups on a repeatedly used development set.

Among the 196 designs with correct directions under both Height and Pair Mix, seven gained numerical success and four lost it. Among the 14 newly directed designs only one passed, offset by one lost pass among the five regressions. Incident Mix with Layout recovered one of 17 newly directed cases. On the 42 unfamiliar graphs the two readers obtained one and two complete directed programs respectively. None passed with any of the three numerical choices.

Pair with Layout failed the numerical, incumbent and unfamiliar graph criteria. We stopped before drawing. The [next diagnostic](incident-witness.md) tests for complete numerical solutions conditional on those newly correct directions.

## Reproduction

Use the [S478 environment](layout-reader-results.md#reproduction) and the [S481 archives](incident-reader-results.md#reproduction). Each stage checks the eight inputs and all 500 by replay.

```bash
DRAW=44bebef0cdb95dbeafe07971321ac7c870f561a6492c0d91d229fcaee40c1185
run_stage experiments.structure.incident_amounts "$ROOT" "$PAIRED" "$DATA"
run_stage experiments.structure.grade_incident_amounts "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_incident_amounts*.py
```

Protocol 303238a8, prediction 8a63f13f, evaluation bc5ac37d, checked aggregates 11c509c1. Full evaluation receipt `a00386bd616d0519a086e4238867a0955d363d5f180b0d6bc5b85867320e9cd4`.
