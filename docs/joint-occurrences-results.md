# Joint success within a group does not transfer to the whole plan

[Protocol](joint-occurrences.md) · [Prediction](../scripts/predict_joint_occurrences.py) · [Scoring](../scripts/grade_joint_occurrences.py) · [All seeds](../reports/jointocc_scores.csv) · [Paired contrasts](../reports/jointocc_effects.csv) · [Support](../reports/jointocc_links.csv)

The group score asks whether every member could be correct on the **same** training example with a single predicted scalar. We evaluated predictions on the original 500 development inputs in each of three Typed runs. The numbers below are sums across runs. The linked groups include 1,648 whose entire set of addresses matched. All 2,633 groups had common training IDs and none required fallback. No coordinates or development targets entered the predictor.

| Reader | Whole linked groups | Ordered programs | Full named programs | 3 mm hits | Gained / lost seams vs Tied |
|---|---:|---:|---:|---:|---:|
| Independent | 510 | 360 | 227 | 24,968 | 85 / 43 |
| Tied | 543 | 362 | 227 | 24,926 | 0 / 0 |
| Joint | 560 | 361 | 228 | 24,966 | 80 / 40 |
| Fixed | 553 | 361 | 228 | 24,966 | 47 / 7 |
| Sum | 539 | 362 | 228 | 24,929 | 25 / 22 |
| Shift | 423 | 339 | 206 | 24,334 | 110 / 702 |
| Uniform | 526 | 351 | 218 | 24,674 | 110 / 362 |

**Stop this branch.** Joint changed 759 group decisions from Tied. It got 21 more groups right than Sum on identical training occurrences and weights. But it lost one complete ordered program against Sum and Tied. Keeping the Tied discrete state and replacing only its scalar attained the same aggregate 3 mm and complete counts as Joint, with fewer changes in which seams passed. The gain and loss columns count actual seams. In the paired contrast table they count positive and negative net changes per image and seed.

Joint got 123, 117 and 121 complete ordered programs. The primary improvement over Independent was one additional pass in 1,500 evaluations (+0.067 percentage points, paired 95% interval [0, +0.20] by image and [0, +0.22] by contour). There was no change in either direction on 111 unfamiliar contours (two passes per run) or 42 novel graphs (zero). With only 904 of 1,500 generated plans matching even the oriented sewing order, 596 could not pass regardless of the predicted operations. Among the 126 novel graph evaluations only 11 matched that order. The declared threshold was nine additional passes, with no loss of local hits. Neither condition held. No new drawings were run.

Use the [Tied files and paths](tied-bundles-results.md). Run `twice scripts/predict_joint_occurrences.py "${d[@]}" "$star"` and `twice scripts/grade_joint_occurrences.py "$star" "$paired" "$refs"`. The full replay flags are `--replay` and `--published`. Receipts begin 3809b557 and 36f743ca. Predictions use the original three planners and three seeds throughout. The controls affect only the linked groups.
