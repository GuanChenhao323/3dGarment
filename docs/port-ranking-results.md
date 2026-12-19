# A structural ranking loss did not recover the new graphs

[Registration](port-ranking.md) · [Train](../scripts/train_port_rank.py) · [Select](../scripts/predict_port_rank.py) · [Evaluate](../scripts/grade_port_rank.py) · [Scores](../reports/portrank_scores.csv) · [Changes and intervals](../reports/portrank_effects.csv)

**The primary development comparison failed.** Typed recovered four of 42 novel graphs after Component selection versus five before. It corrected one mistake and introduced two. Local and Whole also reached four. Of the nine cases with a correct candidate, five were missed. Four of those selections had incorrect panel or stitch counts. The fifth had both totals correct but connected the wrong panels. On the other 33 images even a perfect choice from this menu could not recover the graph.

| Source on 42 | Base | Local | Whole | Component | Shift | Best in menu | Correct graph missed by Component, wrong counts / wrong links |
|---|---:|---:|---:|---:|---:|---:|---:|
| Typed | 5 | 4 | 4 | 4 | 4 | 9 | 4 / 1 |
| Shuffled | 6 | 5 | 5 | 6 | 5 | 12 | 6 / 0 |
| Marginal | 8 | 7 | 6 | 4 | 4 | 13 | 7 / 2 |

Each scorer ranks up to four frozen generated plans per design by the sum of logits for panel presence and link multiplicity. The last two training variants added a contrastive loss over nearby entire graphs or individual balanced switches. Neighbors exclude the training image itself. Of 10,000 training images, 1,595 had no distinct alternatives in either construction. Component had 70,583 unique negative examples within anchors and Whole had 44,837. The matching controls initialization, updates, dropout, data and order. It cannot isolate negative count from the kind of change. Negative labels reflect different named graphs and can include anonymous equivalents. The three planners use the same fitted scorer within a method.

On all 500 Typed images, Component corrected 23 graphs and spoiled 21. The change was +0.4 percentage points (95% image interval −2.2 to +3.0). It recovered 299 oriented orders versus 296, 115 complete ordered programs versus 113 and the same 72 named programs. On 111 unfamiliar contours the graph counts were 32 versus 29. None of these improves the primary result. Mean score deficits to the best correct alternative on missed Typed novel cases were 1.499 for Component, 1.939 for Local and 2.396 for Whole, in each scorer's own logit units. The different scales do not support direct comparison of confidence. We keep the original plans.

The menu ceiling is reference-selected. The earlier blind vote uses different candidates and has no fixed-menu deficit. The tables encode unavailable deficits as −1. The [follow-up audit](port-reach.md) separates truncation from the lack of a candidate. We use the same independent checks and no drawing or assembly claim.

Use the [Typed paths](typed-links-results.md#replay) and [component archive](port-components-results.md). Run `twice scripts/train_port_rank.py "${d[@]}" "$paired" "$star"`, `twice scripts/predict_port_rank.py "${d[@]}" "$star"` and `twice scripts/grade_port_rank.py "$star"` in that order. On an existing archive use one full invocation for retraining, `--replay` for selection and `--published` for grading. Receipts begin 87eb79d2, 51b59149 and 245048da.
