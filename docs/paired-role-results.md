# S224. A plain role correction outperforms the paired training loss

[Protocol](paired-role-training.md) · [Replay](paired-role-replay.md) · [Scores](../reports/paired_role_scores.csv) · [Paired changes](../reports/paired_role_pairs.csv) · [Decision](../reports/paired_role_gate.csv)

The [exchange test](plan-matched-exchange-results.md) found that each image's own request vector recovered more directed sets than random assignment among identical generated layouts. We tested whether training on this distinction improves the commands a single image receives at inference.

## Matched training

The three new readers started with the same zero correction to Separate and the same frozen image and seam features. They saw the same ordered batches of 10,000 training designs for 12 epochs. On each of the 4,686 designs with a partner, the two augmented losses compared identical actions with different role masks. The independent loss asks each image to prefer its own roles separately. The paired loss asks whether their summed evidence favors the correct assignment. The ordinary cross-entropy branch received no additional penalty. No branch could change the layout, stitch addresses or conditional ratio predictions.

| Branch | First epoch CE | Final CE | First epoch pair penalty | Final pair penalty |
|---|---:|---:|---:|---:|
| CE |.12928|.08583|.17453|.09859|
| Independent |.12982|.07993|.16974|.05803|
| Paired |.12967|.07934|.16406|.05356|

The table averages terms during training before multiplying the selected penalty by 0.25. It includes zero penalty contributions on unpaired designs. The pair penalty is computed for every branch but added to the objective only for Paired. The 128-image pilot reproduced all weights and logs (`4b02a7f6`). The full fit receipt starts with `07e215e3`.

## The extra assignment loss did not improve single-image directions

Each row uses only its own image at inference. A hit requires all indicated conditions on the entire drawing. The 199 incompatible orders remain failures. The last column requires the correct location and direction of every gather as well as every amount within tolerance. It omits the nongather operations.

| 500 images | Count | All sites | All donors | All gather amounts |
|---|---:|---:|---:|---:|
| Original |221|220|212|144|
| CE |240|237|231|147|
| Independent |231|228|224|146|
| Paired |232|230|224|146|

The primary Paired versus Independent comparison gained 13 and lost 13 directed sets. Its difference was zero with a 95% interval of [−2.13, 1.96] percentage points by generated plan. Paired gained 22 and lost ten against Original, but gained nine and lost 16 against CE. On the 296 separated designs Paired recovered one complete numerical set against two for each other branch. The registered decision is to keep Original for drawing and refrain from tuning the penalty. [Pair-level diagnosis](paired-role-advantages-results.md) measures which preference failed.

## A useful control result

| Whole directed sets | Original | CE | Independent | Paired |
|---|---:|---:|---:|---:|
| Repeated plans (259) |157|169|164|168|
| Singletons (241) |55|62|60|56|
| Separated from 1.10 (296) |70|86|80|79|
| Unfamiliar contours (111) |7|12|10|10|
| New graphs (42) |0|0|0|0|

Relative to Original, CE gained 24 directed sets and lost five, a difference of 3.80 percentage points [1.92, 5.89] by generated plan. It gained four and lost one for all gather amounts [−0.20, 1.55 points]. On separated designs it gained 20 and lost four directed sets yet added and lost no complete numerical sets. The same two designs passed. Better directional recovery alone leaves the principal amount failure intact. We identified CE as the strongest branch on these development data. It is an exploratory control result.

The full prediction receipt begins with `f29f7ffe`, independent grade with `1186a566`. The prediction replay checked every original probability, command and median bin before evaluation. All six population counts and all 144 paired contrasts can be checked with `python -B -m pytest -q -p no:cacheprovider tests/test_paired_role_reports.py`.
