# S250. Image-conditioned selection of a complete bundle

[Design](height-bundle-choice.md) · [Decoder](../experiments/structure/predict_bundle_choice.py) · [Independent checks](../experiments/structure/grade_bundle_choice.py) · [Scores](../reports/bundle_choice_scores.csv) · [Paired differences](../reports/bundle_choice_pairs.csv) · [Decision](../reports/bundle_choice_gate.csv)

## A decision shared by all seams between two panels

We kept the 500 autonomous [Height](height-routing-results.md) proposals, including the exact edge addresses and flips. Each pair of panels can share several seams. A numerical choice that agrees with one seam in one training example and another seam in a different example may fail to meet both requests on either design. We therefore counted the examples satisfying all of them together.

Let *h* denote a training refinement for one bundle. It specifies the types and donor sides and distinguishes minimum gathers from larger ones. For candidate *c*, let *H(c,h)* be the fraction of examples in *h* where all commands in *c* have the correct type and side and meet the 3 mm test on the training receivers. A gather of 1.1 can satisfy some requests above 1.1. We evaluate those requests even when the refinement differs.

Joint maximizes the sum of *H(c,h)* weighted by the Height model's conditional probabilities over *h*. This estimates whole-bundle agreement under the assumption that the training examples within a refinement represent the test-time amount distribution. As a result, a concentrated set of amounts can outweigh a more probable operation whose amounts vary widely. We report type and donor errors separately to check the cost of that trade.

The [two training menus](compact-command-bank.md) yielded 12,237 candidate vectors across 3,207 refinements after removing duplicates within each refinement. The support calculation used only 10,000 training designs. The original medians reproduced their archived hit counts. No coordinate solver or development reference enters prediction.

- Height uses the highest-probability refinement and its original medians. Mode uses the most frequent refinement and its medians.
- Fixed uses the same score as Joint but can change only the amounts within Height's chosen refinement.
- Prior weights by training frequency. Shift uses probabilities from the image 250 positions away while keeping the original generated layout.

## More correct commands came with fewer correct gather labels

All six readers had 10,159 matched stitches, 14,004 predictions and 14,266 targets. Only 155 designs had all named addresses correct. A type hit requires the correct operation. Side additionally requires the correct donor where relevant. The 3 mm column requires both and tests the numerical request on the independent receiver. Complete requires every command and address on the design. Changed counts individual instructions relative to Height.

| Reader | Type | Side | 3 mm | Complete / 500 | Changed |
|---|---:|---:|---:|---:|---:|
| Height | 9,613 | 9,557 | 8,535 | 77 | 0 |
| Mode | 9,285 | 9,232 | 8,253 | 72 | 1,387 |
| Fixed | 9,613 | 9,557 | 8,554 | 79 | 2,721 |
| Prior | 9,124 | 9,057 | 8,515 | 75 | 3,048 |
| Shift | 8,699 | 8,573 | 8,218 | 64 | 3,437 |
| Joint | 9,461 | 9,407 | 8,601 | 81 | 2,737 |

Joint gained five complete programs and lost one versus Height. The net increase of 0.8 percentage points had a 95% interval of 0.00 to 2.15 points from resampling 325 contour groups. The net gain was six over Prior (1.20 points, 0.19 to 2.63) and two over Fixed (0.40 points, 0.00 to 1.00). Joint gained 66 correct instructions relative to Height but lost 152 correct types and 150 correct directed roles. The intervals for the latter two changes exclude zero. On the 111 unfamiliar contours Joint and Height each recovered four complete programs. All six readers recovered zero on the 42 new graphs. Only one had complete named addresses.

**Decision.** The registered requirement of five net additional complete programs and the requirement to preserve type and donor accuracy both failed. Keep the baseline. We did not project these proposals. A complete program here says nothing about geometric execution.

## Which operations account for the difference?

We examined the [independent target types](../reports/bundle_choice_types.csv) after the decision. The two gather rows split on whether the target ratio is 1.1 within numerical tolerance. Counts in the last two columns compare Joint with Height on individual stitches.

| Reference | Matched | Correct type, Height → Joint | Correct at 3 mm, Height → Joint | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Equal length | 8,081 | 7,913 → 7,979 | 7,913 → 7,979 | 66 | 0 |
| Ease | 536 | 389 → 394 | 332 → 338 | 14 | 8 |
| Minimum gather | 119 | 119 → 119 | 119 → 119 | 0 | 0 |
| Larger gather | 1,423 | 1,192 → 969 | 171 → 165 | 92 | 98 |

The net increase of 66 came entirely from equal-length seams. Among larger gathers, equality predictions rose from 121 to 276 and ease predictions rose from 110 to 178. This loss of 223 correct gather labels outweighed the type gains elsewhere. Changing only the amounts in Fixed preserved the types and raised valid larger gathers from 171 to 181. The comparison reveals a conflict between two objectives. Maximizing the estimated probability of meeting a tight tolerance may discard a likely gather if its amount is uncertain. The distinction matters when editing a design that must retain its fullness.

## Why a lower-probability operation can win

Consider a single 180 mm receiver. Suppose the conditional probabilities are 0.40 for equality, 0.30 for a gather at 1.20 and 0.30 for a gather at 1.40 with the same donor. Both gathers fall in the same larger-gather refinement. Predicting the most probable operation selects gathering with probability 0.60.

For a request of ratio *r*, a predicted ratio *q* passes the numerical test when 180 |*q* − *r*| / *r* ≤ 3. The two allowable intervals are [1.18, 1.22] and approximately [1.377, 1.423]. They are disjoint. Even with a continuous choice, a single gather ratio succeeds with probability at most 0.30. A predictor maximizing complete command success selects equality, which passes with probability 0.40. It would remove the requested fullness whenever the intended operation was gathering. This example assumes exact probabilities. No calibration failure is needed.

![A hypothetical choice between equal length and two gather amounts, followed by observed changes in operation and numerical accuracy](../paper/bundle_choice.svg)

The illustration explains a possible mechanism. The development counts establish the trade between the metrics. They do not show that the model estimates the true probabilities. Regenerate the figure with `python -B -m experiments.structure.plot_bundle_choice`.

## Reproduction

Use the [Height setup](height-study-replay.md) and the [compact training menus](ordered-dictionary-results.md#reproduction). Revision `50e8ad34` decodes. Revision `f12e088d` grades. Prediction support starts with `e9cb3ef20ab428ec`. First eight and full predictions start with `898b1fc20c344ca4` and `86f58781f5f5456c`. Append `--published` to each full invocation to verify against the per-image archives and corresponding public tables.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_bundle_choice.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_bundle_choice "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_bundle_choice "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_bundle_choice "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" --full
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_bundle_choice.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_bundle_choice "$star" "$paired" "$refs" "$(sha256sum "$star/bundle_choice/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_bundle_choice "$star" "$paired" "$refs" "$(sha256sum "$star/bundle_choice/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_bundle_choice "$star" "$paired" "$refs" "$(sha256sum "$star/bundle_choice/all/done.json"|cut -d' ' -f1)" --full
```

First-eight and full grades start with `5bf753ed28094ff8` and `034249f545a9ed72`. Verify the exploratory breakdown on the same archives with this command.

```bash
set -o pipefail
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_bundle_choice "$star" "$paired" "$refs" | cmp - reports/bundle_choice_types.csv
```
