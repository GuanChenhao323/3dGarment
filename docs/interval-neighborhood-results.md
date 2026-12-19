# Predicting role vectors and continuous amounts together

[Protocol](interval-neighborhood.md) · [Same-anchor control](interval-matched.md) · [Counts](../reports/intmetric_all.csv) · [Contrasts](../reports/intmetric_effects.csv) · [Transitions](../reports/intmetric_changes.csv)

The learned interval reader passed the development screen for [drawing verification](interval-drawings.md). It recovered an average of 120 complete ordered programs per 500 images, up from 112.33 on the same autonomous Typed plans. **The matched role-only objective also recovered 120.** The result supports testing the reader and its decision rule on drawings. It does not isolate a benefit of numerical supervision.

| Reader | Ordered complete by structural seed | Named complete, pooled | Local hits, pooled |
|---|---|---:|---:|
| Original | 113 / 112 / 112 | 211 | 24,533 |
| Mode | 106 / 102 / 106 | 194 | 23,897 |
| Axis | 109 / 110 / 109 | 210 | 24,482 |
| Uniform | 116 / 111 / 117 | 210 | 24,700 |
| Cosine | 110 / 110 / 111 | 204 | 24,709 |
| Shift | 110 / 103 / 109 | 198 | 24,211 |
| Role | 121 / 118 / 120 | 225 | 24,852 |
| Matched | 121 / 118 / 121 | 226 | 24,876 |
| Fixed | 115 / 114 / 115 | 216 | 24,609 |
| Median | 119 / 115 / 115 | 219 | 24,924 |
| Joint | 122 / 117 / 121 | 227 | 24,968 |

The seeds are 1212, 1214 and 1215. Local hits use fixed named addresses, with 42,798 target requests across the three repetitions. Ordered recovery allows renaming and ignores free-edge subdivisions while retaining the cyclic order and sewing flips. Neither check imposes geometry. The three structural fits share a single trained interval reader. Relative to Original the paired difference was +1.53 percentage points. Percentile intervals were [+0.13, +3.00] by image and [+0.47, +2.68] by 325 signed-contour groups. These are development contrasts after repeated work on the same designs.

Of 37 newly complete plans, 17 had failed type, five direction and 15 amount. Two of the 14 regressions lost type and 12 lost amount. Changing only the amount on the newly selected roles gained 23 and lost 12 against Median. Joint and Matched had eight unique wins apiece. Relative to Role the difference was a single plan. The original and new readers recovered the right direction on 27,391 and 27,295 named stitches respectively. The gain in local 3 mm hits coexists with a loss in direction recovery.

On the [111 unfamiliar contours](../reports/intmetric_unseen.csv) the three Typed fits produced six complete programs combined versus five previously. On [42 novel graphs](../reports/intmetric_novel.csv) both totals were zero. Even with reference selection across all twelve plans, Joint reached one novel design. Uniform and Shift reached one each as well. The [seven feasible designs](ordered-amounts-results.md) under reference-assisted vector and scalar choice remain largely inaccessible.

The training table, parameters, raw plans and case predictions remain private. Run the training scripts for [Joint and Role](../scripts/train_interval_neighbors.py) and [Matched](../scripts/train_interval_matched.py), then [predict](../scripts/predict_interval_neighbors.py) and [grade](../scripts/grade_interval_neighbors.py), each with `--first` before the full invocation. The last two accept `--published` for replay. The scorer pins the prediction receipt. Aggregate tables contain no input records.
