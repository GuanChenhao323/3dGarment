# S454. Where does support for a different stitch count go?

[Protocol](count-challenge.md) · [Generator](../experiments/structure/count_challenge.py) · [Evaluation](../experiments/structure/grade_count_challenge.py) · [Decision](../reports/count_challenge_gate.csv)

## A count change with its best compatible drawing

We started with the panel set that Height generated from each development image. For each panel pair, including self joins, we summed the model probabilities of all bundles with the same multiplicity. Whenever a different count had greater probability than the selected count, we imposed it and optimized the complete layout under the original score. All other counts, masks and addresses were free. We recomputed commands at the new addresses with the original image. This includes every one of the 82 inputs on which [S452](cover-count-marginals-results.md) exceeded a resource limit.

Let $z_b$ denote the logit of bundle $b$ after pooling command variants. Within each pair define $g_c$ as the log of the sum of $\exp z_b$ over options with count $c$. Each selected logit decomposes as $g_c + (z_b - g_c)$. Taking differences between the constrained and original plans yields

$$
F = M + G_{\rm focal} + G_{\rm other} + A_{\rm focal} + A_{\rm other}.
$$

$M$ is the change in panel mask scores. $G$ measures the change in pooled count scores. $A$ is the change in within-count log probability for the actual indexed bundle, including orientation. The focal pair is the one we changed deliberately. A proposal has positive focal $G$ by construction, while $F$ cannot be positive because Height optimized the unconstrained score. These are score differences, with no causal interpretation.

For each proposal, Net sums both $G$ terms. Agree also requires that removing either branch of the image model by replacing its standardized input with zero reduces Net. Shift substitutes the local features of the image 250 ranks away in the local contribution test. The proposed plans are held fixed when comparing scores. The standardized zero vector retains biases and nonlinear layers. Both controls and Agree use the original image to rank surviving proposals. Focal uses the focal count gain alone. All policies can keep Height when no candidate qualifies. Only the held-out evaluator knows which changes corrected errors.

## Candidate quality

Of the 500 images, 143 produced 411 challenges. Coverage was feasible for 271 proposals on 113 images. The remaining 140 proposals were infeasible and none reached the search limit. Of the 411, 96 proposed the correct count on a previously wrong pair between retained panels. This includes the 58 such events from the 418 completed cases of S452. Another 224 would spoil a correct count, 16 would exchange one error for another and 75 involved extra panels.

![Mean costs and paired graph outcomes](../paper/count_challenge.svg)

Among feasible challenges, the mean gain for the focal count was similar for the 84 corrections (+1.24) and the 140 newly wrong counts (+1.28). In 56 of the 84 corrections another count also changed. The focal gains in these 84 proposals summed to 104.351 and the other count terms to −98.577. The largest mean costs came from panel masks (−5.31) and addresses on other pairs (−4.25). Focusing on the count terms alone still left 53 corrective and 88 damaging proposals with positive Net. The two image tests left 20 of each before choosing one plan per image. The [terms table](../reports/count_challenge_terms.csv) stores sums in thousandths of a score unit. Several proposals can come from the same design.

## Paired outcomes

| Policy | Edits | Graph gains / losses | Graphs / 500 | Signed orders / 500 | Discrete contours / 500 | Named programs / 500 | Graphs / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Height | 0 | — | 331 | 323 | 195 | 77 | 8 |
| Focal | 113 | 10 / 34 | 307 | 298 | 186 | 76 | 6 |
| Net | 78 | 7 / 19 | 319 | 309 | 191 | 76 | 7 |
| Agree | 27 | 4 / 6 | 329 | 320 | 194 | 77 | 7 |
| Shift | 23 | 2 / 6 | 327 | 319 | 193 | 76 | 7 |
| Reference choice per metric, including Height | — | 12 / 0 | 343 | 332 | 202 | 77 | 9 |

Agree corrected 13 focal counts and broke 14. Other pairs contributed eight corrections and seven new errors, leaving the [total number of count errors](../reports/count_challenge_counts.csv) unchanged. Relative to Height the graph difference was −0.4 percentage points (95% paired interval −1.70 to +0.85, resampling 325 contour groups). Relative to Shift the difference was +0.4 points (−0.38 to +1.25). These are [development comparisons](../reports/count_challenge_pairs.csv) after repeated experiments on this split.

On the 111 unfamiliar contours the [full pool](../reports/count_challenge_scores.csv) contained 41 graph successes including the original 38. On the 42 unfamiliar multigraphs it added just one. Among the 26 common misses no plan even recovered the total number of stitches. Each reference choice gives a separate upper bound on this list and is unavailable at inference. Unfamiliarity here refers to training support within the same procedural source.

The registered rule stops selection experiments on this list. Keep Height and change which plans can be proposed. One question for a different generator is whether it can coordinate several count changes when no single pair favors moving first. These results concern discrete structure. They do not test coordinate accuracy, sewing execution or simulation.

## Reproduction

Use the [S450 environment, inputs and run_stage](repeated-presence-results.md#reproduction) and the [S452 archive](cover-count-marginals-results.md#reproduction) on the research server. Recompute the figure from the published tables.

```bash
DRAW=405646e3f7dd62feebd401bf892461cafc191ab7c07204e9755b157cda4d490e
run_stage experiments.structure.count_challenge "${inputs[@]}"
run_stage experiments.structure.grade_count_challenge "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_count_challenge.py tests/test_grade_count_challenge.py tests/test_count_challenge_tables.py
python -B paper/plot_count_challenge.py
```

Protocol e0eaab4c, proposal code be95c293, evaluation 2c95554e and tables 130af77c. The eight-image pilot and full run each replayed. Full evaluation receipt `ffa504267602702da6c3da0168a44e53f844b4bb465dd79b5cbca85fcf0b5372`. Individual plans and scores stay on the server.
