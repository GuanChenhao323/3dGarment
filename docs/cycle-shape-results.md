# What the panel outline tells us about a seam

The two [8B image generators](paired8-results.md) still produce their own outlines and links. On the 500 Geometry images a reader using relative panel shape recovered every operation and donor on 139 designs. A procedure lookup did so on 116. When both used the same amount estimator, **each recovered 87 programs within 3 mm**. The 23-design difference in donor recovery was concentrated in designs with difficult gather ratios.

![Stage counts on the Geometry outputs and a separate diagnostic on Shape-only donor successes](../paper/cycle_shape.svg)

## Is supplying the sewing order enough?

For this [diagnostic](given-cycles.md) we gave the existing Graph reader the correct boundary size of every panel, cyclic order, partners and flips along with the image. No coordinates, curve types or amounts entered the network. The prediction stage only opened the geometry validation stream. Independent declarations entered after predictions were sealed.

On the 42 new panel multigraphs the initial Graph run got every operation type right on five and the direction right as well on four, with two full passes. Of the 16 new graphs that the previous candidate menu could express in sewn order, one had all donors correct with the supplied graph. Of the remaining 26, three did. At the given addresses, 30 designs had more than four directed errors and only 11 had every correct directed decision among the top two including ties. The [per-stitch audit](../reports/given_seams.csv) records 90 type errors on 122 ease seams, 140 on 518 gathers, and 100 on 1,554 equality seams. These counts concern a single trained reader. They cannot establish intrinsic ambiguity.

**Numerical sensitivity.** The [initial comparison](../reports/given_designs.csv) found two donor verdict changes among 361 proposals with the same signed boundary graph as the supplied input. The differences column repeats this Graph check for each reader row. In isolated replay both cases had opposing donor logits separated by less than 0.000002, near the 0.000001 tie threshold. Batched and isolated single-precision predictions could fall on different sides of that threshold. The [double-precision replay](../reports/precision_cycles.csv) retained the original tie rule, inputs and weights. It restored agreement on all 361, including amounts. Across 26,580 candidates one donor verdict changed, with no change in any 3 mm verdict. On supplied graphs the sewn donor count became 212 instead of 214. The 42-design results and the original Typed choices were unchanged. We use the double-precision results below.

## Which shape cues transfer?

We [trained two additional readers](cycle-shape.md) using the same 301,662 training seams, image features, batch sequence, 12 epochs, and seed 1212. New input weights start at zero. The readers initially compute the same function. Shape adds edge primitive, directed unit chord, within-panel midpoint, aspect and relative chord size. It omits absolute dimensions and placement. It retains the local axes of each panel. Metric adds log chord length and the log ratio between partners. All three ignore the original commands in the drawing. Procedure is the existing training-address lookup. Emitted uses Program's original commands.

The [counts](../reports/shape_cycles.csv) require a single cyclic correspondence preserving stitch partners and flips. The first four outcome columns ignore unsewn positions. The final column also preserves every unsewn edge. No geometry was adjusted in this comparison. A complete program requires the correct operations and donors and a receiver error at most 3 mm on every stitch. Supplied geometry is privileged.

| Input | Reader | Order | Type | Donor | Through 3 mm | Full boundary and 3 mm |
|---|---|---:|---:|---:|---:|---:|
| Supplied | Graph | 500 | 235 | 212 | 126 | 126 |
| Supplied | Shape | 500 | 284 | 261 | 124 | 124 |
| Supplied | Metric | 500 | 355 | 336 | 134 | 134 |
| Geometry | Graph | 189 | 130 | 120 | 79 | 55 |
| Geometry | Shape | 189 | 150 | 139 | 77 | 53 |
| Geometry | Metric | 189 | 127 | 123 | 70 | 50 |
| Geometry | Procedure | 189 | 122 | 116 | 82 | 60 |
| Program | Graph | 182 | 120 | 112 | 79 | 52 |
| Program | Shape | 182 | 142 | 133 | 76 | 50 |
| Program | Metric | 182 | 114 | 107 | 66 | 48 |
| Program | Procedure | 182 | 117 | 111 | 78 | 54 |
| Program | Emitted | 182 | 141 | 132 | 86 | 58 |

The [paired results](../reports/shape_pairs.csv) include all 500 inputs with 26 Geometry and 32 Program rejections counted as failures. On Geometry, Shape gained 27 whole donor assignments over Graph and lost eight, for a net 19 (95% interval 8 to 31). Against Procedure the difference was 23 (10 to 37), with 36 gains and 13 losses. At 3 mm the difference against Procedure was −5 (−13 to 2). Intervals are paired percentile intervals over 10,000 design resamples at seed 1212. They are exploratory, conditional on one training seed and the previously used development split.

On supplied new graphs, Metric gained 12 donor assignments over Graph and lost one. Neither generator recovered a sewn order on these 42. To [isolate the change in geometry](../reports/shape_transfer.csv) we used the same designs with matching entire signed boundary graphs. Among the 122 such Geometry cases, Metric's full-boundary donor count fell from 100 on supplied coordinates to 85 on generated ones (four gains, 19 losses). Shape went from 93 to 90 (one gain, four losses). Graph remained at 79 with no changes. On the 109 corresponding Program cases Metric dropped from 88 to 69, Shape from 79 to 78 and Graph stayed at 68. This subset excludes all failures of boundary generation. The [replacement criterion](../reports/shape_gate.csv) was missed by both readers.

## What happened to the 23 additional designs?

We [crossed the same roles](cycle-amounts.md) with two [training estimators](contour-conditioned-amounts.md). Frequency maximizes empirical 3 mm coverage in a role-matched training pool. Contour weights those observations by proximity to generated donor and receiver lengths. The bank can use named addresses even when the role reader itself is anonymous. On Geometry, the [complete program counts](../reports/cross_totals.csv) were as follows.

| Role decision | Own amounts | Frequency | Contour | Contour with full boundary |
|---|---:|---:|---:|---:|
| Graph | 79 | 83 | 84 | 58 |
| Shape | 77 | 86 | 87 | 60 |
| Procedure | 82 | 87 | 87 | 62 |

Shape gained ten programs over its own scalar head without losing any (4 to 17). The [paired comparison](../reports/cross_pairs.csv) with both methods using Contour gave six gains and six losses versus Procedure (−7 to 7), and five gains and two losses versus Graph (−2 to 8). The net gain over Graph was below five, and Shape lost two full-boundary programs on balance against Procedure. We [kept the existing execution comparisons](../reports/cross_gate.csv).

Among 303 designs with a reference gather other than 1.1, Shape recovered 49 complete directed programs before checking amounts, against 25 for Procedure. Among the remaining 197 designs, the corresponding counts were 90 and 91. Thus the overall difference of 23 decomposes into +24 and −1. With Contour the two differences at 3 mm were +1 and −1.

## Missing examples or missing the right choice?

An [earlier support test](contour-amount-support.md) queried the Program generator on fixed evaluator matches. Here the input is the Geometry generator. The two readers can succeed under different cyclic correspondences, and we require one correspondence to work for every stitch within each program. The four-choice results apply to this specific greedy list. They are not an upper bound on every possible list of length four.

We [sealed up to four suggestions](cycle-options.md) per directed stitch without seeing the validation labels. After the first Contour prediction, remove the weight of observations it already satisfies and maximize remaining training coverage, at most three further times. In evaluation only, also allow the closest value in the matched pool or in all training observations of that type. For a fixed target receiver error is monotone in absolute value difference, so nearest-value testing is sufficient. We enumerate compatible start edges for each connected component, retaining the highest stage satisfied by all its stitches. A bottleneck assignment chooses a bijection of components. This allows different choices at each stitch while requiring one correspondence for the garment. Every original order, type, donor and scalar verdict was replayed.

| Geometry subset | Designs | First choice | Up to four | Address pool | Whole type pool |
|---|---:|---:|---:|---:|---:|
| Both recover all donors, Shape amounts | 103 | 81 | 84 | 100 | 103 |
| Both recover all donors, Procedure amounts | 103 | 81 | 84 | 100 | 103 |
| Only Shape recovers all donors | 36 | 6 | 8 | 24 | 36 |
| Only Procedure recovers all donors | 13 | 6 | 8 | 13 | 13 |

Only the first choice is autonomous. The remaining columns are [reference-assisted ceilings](../reports/option_support.csv), with no guarantee that the right value can be inferred from the image. Another 37 designs had the right sewing order and neither method recovered every donor. The other 311 missed the sewing order. On the 36 Shape-only designs, 28 had at least one nonmodal gather. Among 30 numerical failures, 12 lacked an admissible value at the selected training address. Of the other 18, only two were recoverable from the short lists. The conditional weighting and candidate support both matter. A next test should distinguish errors in the two generated lengths from bias toward the frequent gather amount at the chosen address. None of these diagnostic interventions demonstrates better execution, garment fit or performance on the reserved set.

## Reproduction

Use the original development server with [the inventory study](panel-inventory-results.md#reproduction), frozen [Contour bank](contour-conditioned-amounts.md), and the variables and `twice` function in [the gather study](gather-order-results.md#reproduction). Use the original environment for binary fit receipts. Keep private inputs, checkpoints, scores and each case on the server. The additional variables are

```bash
paired="$data"
addr="$a"
args=("$features")
out="$z/conditional_amounts"
```

In a clean installation with these prerequisites run the following stages in order.

```bash
twice scripts/predict_given_cycles.py "${args[0]}" "$paired" "$star"
twice scripts/grade_given_cycles.py "$paired" "$refs" "$star"
twice scripts/replay_cycle_precision.py "${args[0]}" "$paired" "$refs" "$star"
twice scripts/train_cycle_shape.py "${args[0]}" "$paired" "$star"
twice scripts/predict_cycle_shape.py "${args[0]}" "$paired" "$val" "$draw" "$star"
twice scripts/grade_cycle_shape.py "$val" "$addr" "$paired" "$refs" "$star"
twice scripts/predict_cycle_amounts.py "$val" "$draw" "$out" "$star"
twice scripts/grade_cycle_amounts.py "$val" "$addr" "$refs" "$star"
twice scripts/predict_cycle_options.py "$val" "$out" "$star"
twice scripts/grade_cycle_options.py "$val" "$addr" "$refs" "$out" "$star"
```

On an existing installation verify the frozen aggregates against all individual records with the following commands. The [daily log](../reports/daily/2026-12-20.md) lists the run receipts.

```bash
nice -n19 "$py" -B scripts/grade_given_cycles.py "$paired" "$refs" "$star" --published
nice -n19 "$py" -B scripts/replay_cycle_precision.py "${args[0]}" "$paired" "$refs" "$star" --published
nice -n19 "$py" -B scripts/grade_cycle_shape.py "$val" "$addr" "$paired" "$refs" "$star" --published
nice -n19 "$py" -B scripts/grade_cycle_amounts.py "$val" "$addr" "$refs" "$star" --published
nice -n19 "$py" -B scripts/grade_cycle_options.py "$val" "$addr" "$refs" "$out" "$star" --published
"$py" -B scripts/plot_cycle_shape.py
```
