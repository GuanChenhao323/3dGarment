# Which structural choices are missing from the predictions?

[Input experiment](design-cues.md) · [Reference intervention](known-counts.md) · [Daily receipts](../reports/daily/2026-12-19.md)

The [description experiment](description-effects-results.md) found 23 described inputs with an anonymous panel multigraph absent from training. For 18 of these, none of the five archived predictions recovered the graph. Our question is whether the frozen inputs can identify a concrete correction that these five missed. A second test supplies the correct answer directly to measure how much it could help.

The distinction is motivated in part by [Suzuki et al., §6](https://arxiv.org/html/2612.24894v1#S6). Requesting a back piece by name tells the generator which part to draw while leaving its hidden construction uncertain. Their setting uses a part name. Here the optional input is a garment description. The measurements below are derived from pattern annotations. None represents a human visibility judgment.

![Graph recovery from predictions and from supplied counts](../paper/design_cues.svg)

## What is absent?

We count panels, self joins, joins between distinct panels of one region, and joins crossing the region boundary, in eight regions. The five archived outputs are Joint, Silent, Caption, Transfer and Cache. A value is missing if none of those five outputs gives the reference number for that particular region and question. The design may still be recognizable. Different choices of panel names can give the same graph.

| Designs | At least one graph hit | All 32 counts in one output | Missing at least one value | Missing panel count | Missing seam count despite available panel count |
|---|---:|---:|---:|---:|---:|
| All 500 |390|384|112|45|95|
| Familiar contour, 389 |336|332|55|18|45|
| Familiar graph with unseen contour, 69 |42|40|27|13|22|
| Unseen graph, 42 |12|12|30|14|28|
| Selected misses, 18 |0|0|18|7|16|

The last two columns overlap. In the last column at least one prediction has the right panel count for the affected region, but none has the right seam count. Across the 18 there were 57 missing values. Each individual value had appeared in that question during training. This says nothing about whether the 32 answers can be realized together. Twelve designs missed the number of torso joins to other regions and eleven missed joins between distinct skirt panels. Seven missed the number of skirt panels. On five, all candidates undercounted internal sleeve joins. One cross-region stitch can affect two measurements.

[Support](../reports/cues_summary.csv) · [All questions by region](../reports/cues_questions.csv). Low and high require every candidate to be on the indicated side. Five predictions can also straddle the correct value without hitting it.

## Can a predictor supply one correct change?

We fitted separate linear predictors on identical 7,556 training designs with available descriptions. The inputs were the 1,440 frozen image features, the 2,048 filtered text features, or both. A design can receive at most one proposed value absent from all five plans. The paired rotation control preserves both modalities of a different input. Every abstention remains in the denominator.

| Input on the 18 selected designs | Correct across 576 questions | Correct among 57 missing values | Correct nomination | Incorrect nomination | Abstained |
|---|---:|---:|---:|---:|---:|
| Training frequencies |373|1|0|18|0|
| Image |482|6|1|13|4|
| Text |450|4|1|16|1|
| Both |489|4|2|12|4|
| Rotated |345|1|0|18|0|

Both inputs predicted 489 of 576 values, but only four of the 57 missing ones. The first figure includes many zeros for absent parts. The two correct nominations versus zero after rotation give a paired difference of +11.11 points (95% design bootstrap interval 0 to +27.78). The specified minimum of three was missed. On all 500 there were 16 correct nominations, 188 errors and 296 abstentions. We did not inject these guesses into a generator. The result concerns this particular readout of frozen features. It cannot establish whether a human or a richer model could infer the missing values.

[Predictions](../reports/cues_probes.csv) · [Decision](../reports/cues_decision.csv) · [Fit](../scripts/probe_design_cues.py) · [Independent audit](../scripts/audit_design_cues.py).

## How much can the correct answer change?

We added exact equalities on the counts to Joint's original image optimization. If the existing optimum already meets an equality it also solves the restricted problem. We reoptimized 1,138 cases across 35 interventions on 500 images. All compiled and passed the specified restrictions. This intervention can reveal how useful the missing information would be under the existing score. It gives no estimate of whether the prediction system can infer that information.

| Provided answers | Graph / 500 | Exact signed contour / 500 | Graph / 42 novel | Exact signed contour / 42 | Graph / 18 misses |
|---|---:|---:|---:|---:|---:|
| None |316|177|6|4|0|
| Eight regional panel counts |360|201|10|4|1|
| 24 regional stitch counts |475|249|32|9|12|
| All 32 |480|249|34|9|13|

With every count supplied, 164 additional graphs were correct and no correct graph was lost. Only 249 of 500 exact signed contours were recovered, the same total as with the seam counts alone. Providing regional seam totals recovered more graphs than giving regional panel totals. The seam conditions give three times as many integers and imply the global stitch count. This comparison is not normalized by information content.

Choosing the most helpful single answer in hindsight, or retaining Joint, recovered 446 graphs. For every one of the 130 gains at least one seam question sufficed. A panel question could recover 39 of the 130. On the 18 selected misses this upper bound was seven. The best single question across these 18 was the number of stitches from the torso to other regions, with four graph matches. It was selected after grading. On the full set the number of internal skirt stitches recovered 27 and lost five, confirming that a true local answer can move the optimizer away from a correct anonymous graph. Even the two correctly nominated missing values in the probe did not recover a graph individually on their respective cases.

[Fixed sets](../reports/known_sets.csv) · [Individual answers](../reports/known_questions.csv) · [Union](../reports/known_union.csv) · [Decision](../reports/known_decision.csv) · [Solver](../scripts/plan_known_counts.py) · [Checks](../scripts/audit_known_counts.py).

## Can two answers resolve the remaining failures?

We tested [all pairs of different questions](paired-counts.md) on the 42 novel graphs. Of 20,832 comparisons, only 286 required a new optimization. The other answers already held at an optimum of the original or single-question problem. A minimizer that remains feasible under a restriction is also a minimizer on the restricted set. We gave priority to the original assignment and then the lower indexed question. No pair failed. This procedure records a specific optimum in the presence of ties.

| Privileged comparison | Graph / 42 | Exact contour / 42 | Graph / selected 18 |
|---|---:|---:|---:|
| Joint alone |6|4|0|
| Joint or any single answer |23|7|7|
| Joint, any single or any pair |27|8|9|
| One fixed pair chosen after grading |19|6|7|
| All 32 answers simultaneously |34|9|13|

Rows two and three use the target to choose a separate witness for each image and metric. The hindsight fixed pair counts stitches from the torso to other regions and stitches between distinct skirt panels. It maximized graph hits on the 42, with 13 gains and no losses against Joint. It also maximized graph hits on the selected 18. A prespecified question on new inputs could perform differently.

All four graphs added by pairs required two distinct regions under this policy. Each had a witness involving two seam counts. Three also admitted a mixed panel and seam witness and one admitted a two-panel-count witness. For one design a pair could work by protecting a count that was already right while changing another. Seven other novel designs matched with all counts supplied and with no tested single or pair. [Pair inventory](../reports/pairedcounts_summary.csv) · [Best fixed pair](../reports/pairedcounts_best.csv) · [Case checks](../scripts/plan_paired_counts.py).

## Where the summary loses information

In a [post hoc inventory](count-collisions.md), grouping 10,000 training examples by the 32 numbers gave 1,908 distinct vectors. In 82 groups, comprising 731 designs, identical vectors occurred with nonisomorphic panel graphs. Even looking up the most frequent graph for each vector in the same data would make 223 mistakes. Specifying the exact panel names as well left eight ambiguous groups of two designs each. Adding each named panel's degree resolved all observed training collisions. This last result is empirical. In general two disjoint three-cycles and a six-cycle on the same six panels can share all named degrees and every regional count if the panels belong to one region. Degree alone cannot distinguish the two graphs.

On 20 development failures at all 32 true counts, 18 generated solutions used the correct set of names. None gave the correct degrees by name. Four preserved the sorted degree sequence. In a separate test, 18 of the 20 exact target assignments could be assembled from the current menu and recompiled with the reference partners and directions. In all 18 the original image objective strictly preferred the incorrect returned plan to that named reference. This tests a particular alternative. It does not rule out a different correct optimum. The other two lacked at least one exact local target option.

The collision result limits a predictor restricted to the count vector alone. The score test reveals a ranking problem for an image-conditioned model with those counts supplied. Neither proves that the underlying images lack sufficient information. [Training collisions](../reports/collision_training.csv) · [Remaining misses](../reports/collision_misses.csv) · [Implementation](../scripts/audit_count_collisions.py).

## Minimum information to exclude cheaper plans

For the seven cases missed by every pair but recovered with all 32 answers, we asked how many correct values suffice to put the fully constrained plan within 0.00001 of the best image cost. We repeated this with a whole region's four answers as the unit of disclosure. Each feasible cheaper alternative must violate at least one supplied answer. We found a smallest set that eliminates the alternatives already observed, reoptimized and added any cheaper winner to that list. Once no cheaper winner appears, the lower bound from the alternatives meets the upper bound from the new optimization, subject to numerical solver tolerances.

| Unit of disclosure | Minimum | Designs | Same plan as with all 32 | Graph correct | Exact signed contour |
|---|---:|---:|---:|---:|---:|
| One count |3|6|6|6|0|
| One count |5|1|1|1|1|
| All four counts of one region |2|6|6|6|0|
| All four counts of one region |4|1|1|1|1|

All 14 searches closed their bounds, using 84 optimization calls in total. In both comparisons every selected plan matched the full solution. A cheaper alternative could itself recover the right graph. The minima therefore apply to the specified objective value. They do not establish how many questions a user must answer to get a correct graph. The choice of which counts to reveal also uses the reference. Even when the plan was recovered, six of the seven signed contours were wrong.

[Protocol](minimum-counts.md) · [Size distribution](../reports/minimum_sizes.csv) · [Search and replay](../scripts/minimum_counts.py).

## Reproduction

Use the [single-CPU development setup](boundary-role-results.md#replay) and the completed [description experiment](description-effects-results.md#reproduction). Set `words` to the private directory of the [encoded descriptions](amount-text.md#replay) containing the `all` and `first` receipts. No raw images, source captions, or new downloads are needed. Keep all case files in the private study directory. New predictions and the reference-assisted interventions live in separate subdirectories.

```bash
"${cpu[@]}" scripts/probe_design_cues.py "${d[@]}" "$paired" "$words" "$star" --small
twice scripts/probe_design_cues.py "${d[@]}" "$paired" "$words" "$star"
twice scripts/audit_design_cues.py "$star" "$paired" "$refs"
twice scripts/plan_known_counts.py "$star" "$paired" "$refs"
twice scripts/audit_known_counts.py "$star" "$paired" "$refs"
twice scripts/plan_paired_counts.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/audit_paired_counts.py "$star"
twice scripts/audit_count_collisions.py "$star" "$paired" "$refs"
twice scripts/minimum_counts.py "$star" "$paired" "$refs"
```

For existing archives the checks below refit the linear predictors, reconstruct the reference answers, independently check all optimized assignments and recompute the public summaries. The minimum-size audit reconstructs intermediate bounds from feasible witnesses and solves the final optimization again. To repeat the single-count optimizations, use `scripts/plan_known_counts.py "$star" "$paired" "$refs" --replay` with the same interpreter and thread limits.

```bash
"${cpu[@]}" scripts/probe_design_cues.py "${d[@]}" "$paired" "$words" "$star" --replay
"${cpu[@]}" scripts/audit_design_cues.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/audit_known_counts.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plan_paired_counts.py "$star" "$paired" "$refs" --verify
"${cpu[@]}" scripts/audit_paired_counts.py "$star" --published
"${cpu[@]}" scripts/audit_count_collisions.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/minimum_counts.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plot_design_cues.py
git diff --exit-code -- paper/design_cues.svg
```
