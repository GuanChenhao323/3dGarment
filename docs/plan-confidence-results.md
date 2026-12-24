# S220. Competition among proposed graphs gives limited evidence about the drawing

[Plan](plan-confidence.md) · [Pair construction](../experiments/structure/plan_confidence.py) · [Scoring](../experiments/structure/grade_plan_confidence.py) · [Association](../reports/plan_confidence_scores.csv) · [Policy differences](../reports/plan_confidence_effects.csv) · [Decision](../reports/plan_confidence_gate.csv)

We compared the first proposal's share of the four exponential scores between designs. All first proposals matched the Joint action streams. A high share means that the first proposal had little competition among these four named graphs. The comparison uses no estimated probabilities of correctness.

## Comparing designs of like size

Within a group with the same predicted number of panels, stitch pairs and gathers, we paired the highest share with the lowest, then the next highest with the next lowest. This formed 137 disjoint pairs covering 274 images. The other 226 had no partner under the protocol. The gather-only subset contributed 74 pairs. “Both complete” requires complete initial geometric correspondence in both Predicted and Equal. “Given order” keeps only pairs where both images had a correct signed order.

| Pairing | Endpoint | Pairs | High passes | Low passes | High only | Low only | Two-sided p |
|---|---|---:|---:|---:|---:|---:|---:|
| Without size controls | Both complete |250|155|23|141|9|<0.0001|
| Same size | Both complete |137|80|67|31|18|0.0854|
| Same size | Signed order |137|113|94|26|7|0.0013|
| Same size | Both complete given order |87|61|64|14|17|0.7201|
| Same size with gathers | Both complete |74|36|27|15|6|0.0784|
| Same size with gathers | Signed order |74|55|47|13|5|0.0963|
| Same size with gathers | Both complete given order |42|28|26|8|6|0.7905|

The 49 discordances on the primary test represent 27 size strata and 36 distinct target orders. The higher score won 31 of 49 (63.3%), below two thirds. The exact sign test exceeded 0.05. The prespecified criterion failed. The difference without size controls was much larger, but changing the pairing also changes the participating designs. These exploratory sign tests do not correct for repeated orders or multiple endpoints. Values rounded to zero in the ten-decimal CSV are below 0.00000000005.

The order result supports an association between the score and recovering connections. Given two correct orders, the 31 discordances covered only 14 distinct target orders and the higher score won 14 times. Prioritize measuring geometric evidence conditional on the proposed structure. Do not choose a construction method by thresholding this score.

## Where does each construction policy help?

Each number below is Predicted minus Equal on the same designs. High and low compare different images. No pair crosses groups in the within-image policy calculation.

| Size-matched side | Images | T2 | Signed verified | Signed Joint | Cut failures | Mean IoU | Mean F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| High |137|+3|+12|+11|−4|+.0113|−.0033|
| Low |137|−11|+6|+6|−3|+.0130|+.0016|
| Unpaired |226|−40|+1|+2|−6|+.0070|+.0029|

The unpaired population contributes 40 of the 48 net T2 losses. Any claim based only on paired high-score designs would miss this population. Mean changes in the table divide the corresponding integer sums by the number of images and one million.

## Replay

Use the [server setup](sewn-spacing-replay.md). Predictions and pairings are sealed separately from grading. Keep the private pair table on the server. Add `--published` to the two experiment invocations to check prior results. Prediction, pair and grade receipts start with `15c1ca54`, `f1103d19` and `faab472f`.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_plan_confidence.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.plan_confidence "$star"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_plan_confidence.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_plan_confidence "$star" "$(sha256sum "$star/plan_confidence/pairs.json"|cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_plan_confidence_reports.py
```
