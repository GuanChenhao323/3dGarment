# Does the image overcome a preference for familiar constructions?

[Prespecified comparisons](image-rival-margin.md) · [Score exchanges](../reports/image_rival_margin.csv) · [Generated layouts](../reports/image_center_scores.csv) · [Paired changes](../reports/image_center_pairs.csv) · [Decision](../reports/image_center_gate.csv)

## S389. Replace the visual input and optimize both sides again

For a supplied target multigraph we let the planner choose its best legal layout, including the boundary order. Subtract the score of the best of 4,392 training layouts. Recompute both maxima when substituting a different image. A positive difference means the target beats the training bank. Open decoding can also select new combinations. A larger difference under the correct image need not make the difference positive.

| Planner on 42 unfamiliar graphs | Substitute | Original margin higher | Original beats bank | Substitute beats bank |
|---|---|---:|---:|---:|
| Joint | Nearest image |41|16|1|
| Observed | Nearest image |41|12|1|
| Joint | Half-bank rotation |42|16|0|
| Observed | Half-bank rotation |42|12|0|

The two planners used the same validation feature vectors for neighbor selection. The nearest other images covered 36 different ranks. Two anchors shared an anonymous graph with the selected neighbor. The rotation used 42 distinct alternatives and none shared the anchor's graph. No comparison failed. These reused observations are dependent. On the 14 new external graphs both models improved the margin on 13 versus nearest and 14 versus rotation. Joint beat the training bank on six and Observed on four. This is a reference-assisted test of sensitivity to the image. It does not identify a fixed bias as the cause or establish that the model distinguishes individual seams.

## S390. Change the scores without supplying the graph

The margin test triggered two autonomous interventions on the original Joint model. Center subtracts one eighth of the mean option score across all 10,000 training images after marginalizing command variants. Frequency subtracts one eighth of the log of each structural option count plus half an observation, with the half added before the logarithm. Per-slot constants cancel. Both keep the same local vocabulary, solver, image-specific operation choices and budgets. The 500 predictions in each arm were sealed before evaluation.

| Population | Method | Correct graph | Signed order | Exact contour | Full program |
|---|---|---:|---:|---:|---:|
| All 500 | Joint |347|336|211|117|
| | Frequency |347|334|211|116|
| | Center |345|329|206|117|
| Unfamiliar contours 111 | Joint |41|35|13|4|
| | Frequency |40|33|10|3|
| | Center |42|32|7|3|
| Unfamiliar graphs 42 | Joint |8|7|4|0|
| | Frequency |8|7|4|0|
| | Center |8|5|3|0|
| New external adjacencies 14 | Joint |3|2|1|0|
| | Frequency |3|2|1|0|
| | Center |2|1|1|0|

The populations are nested. All plans were legal. On 42 unfamiliar graphs, Center gained two graph matches and lost two compared with Joint. It lost two signed orders without adding any. On all 500 Center gained 12 and lost 19 signed orders (−1.40 points, 95% contour bootstrap interval −3.61 to +0.69). Three full program gains offset three losses. Full checks signed order and execution requests within tolerance on the reference addresses. There is no new coordinate or simulation result here. Neither correction justified changing the original planner. We fixed the coefficient before scoring and stopped here.

## Reproduction

Start with the private [observed graph study archives](observed-graph-results.md). Set PYTHONPATH to the repository root and scripts and use a single CPU thread. All inputs are the same frozen archives. ROOT points to the private study directory, FT, TOWER and CELLS to the cached image feature sources, and REFS to the development reference file. Use the pilot before the full population. The conditional score diagnostic requires the previously sealed plans.

```bash
set -e
receipt() { sha256sum "$ROOT/$1/all/done.json" | cut -d' ' -f1; }
diag=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$ROOT" "$TOWER" "$CELLS" "$(receipt observed_graph_fit)" "$PAIRED" "$REFS" "$(receipt grade_observed_graph)")
draw=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS")
for phase in "" "--full"; do
  python -B -m experiments.structure.image_rival_margin "${diag[@]}" $phase
done
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.predict_image_center "${draw[@]}" $phase
done
for phase in "" "--full"; do
  python -B -m experiments.structure.grade_image_center "$ROOT" "$PAIRED" "$REFS" "$DATA" "$(receipt image_center_plans)" $phase
done
```

Use --full --published on each module instead to verify the sealed runs. The pilot is part of the full evaluation. Source code covers the [margin](../experiments/structure/image_rival_margin.py), [prediction](../experiments/structure/predict_image_center.py), and [independent grades](../experiments/structure/grade_image_center.py). The CSV suffix micro indicates millionths of a natural log unit. The paired interval table uses millionths of the sample proportion.

| Stage | SHA-256 |
|---|---|
| Image substitution | `a5f5eac7a4986aa99102c40031a01e23ef426b0ddd3592378ac5d5ecbce30cbd` |
| Blind correction | `eb0875a84cee6a8faccfcaf10e5cbaa7d572837fe0b4b881073cd328d0720c93` |
| Grades | `63ed754998dc5af4cb580583b347ceabf72cb33f5096858e64079771d915b1d3` |
