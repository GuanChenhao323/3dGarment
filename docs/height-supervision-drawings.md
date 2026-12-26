# S246. Image supervision beats shuffling but has no clear advantage over lookup

[Protocol](height-supervision.md) · [Structural results](height-supervision-results.md) · [Scores](../reports/supervision_drawing_scores.csv) · [Paired contrasts](../reports/supervision_drawing_pairs.csv) · [T2 decomposition](../reports/supervision_drawing_t2.csv) · [Overlap](../reports/supervision_drawing_overlap.csv) · [Decision](../reports/supervision_drawing_gate.csv)

On 500 development images, learning the association between a design and its local sewing instructions gave **ten additional joint successes compared with shuffled supervision**. The advantage fell to one design against an equally sized layout model followed by lookup. That model verified three more drawings than the supervised generator. Neither lookup comparison establishes a gain in joint success, and the registered test of benefit beyond lookup failed.

## What was held fixed?

The four planners used the same training designs, frozen visual features, window assignments, batch order, schedule, structural vocabulary and exact-cover decoder. Each generated its own panels and pairs. A common coordinate decoder produced the curves, followed by the same projection with a 10 mm L1 cap. Height, Marginal and Shuffled have identical parameter counts. Height learns the actual refinement on each local bundle. Marginal sums over refinements and receives only the structural label. Shuffled preserves local class counts while permuting the training assignments within each structural option. Direct uses a smaller head with one score per structural choice. Direct and Marginal retrieve the most common training instruction vector only after layout generation. Raw has no commands. Every arm retains all failures in its denominator.

## Outcomes on the same 500 inputs

| Planner and rule | Complete map | T2 | Verified | Complete commands | Joint | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct raw | 192 | 0 | 0 | — | — | 78 | .747146 | .766288 |
| Direct equality | 192 | 96 | 70 | 43 | 38 | 73 | .742640 | .771251 |
| Direct lookup | 192 | 107 | 86 | 93 | 75 | 71 | .744538 | .767868 |
| Marginal lookup | 193 | 108 | 86 | 93 | 77 | 76 | .744004 | .767492 |
| Shuffled emitted | 194 | 94 | 74 | 80 | 68 | 76 | .742839 | .771542 |
| Height raw | 189 | 0 | 0 | — | — | 81 | .746837 | .766135 |
| Height equality | 189 | 98 | 69 | 40 | 36 | 76 | .742428 | .768765 |
| Height lookup | 189 | 105 | 84 | 92 | 74 | 73 | .744215 | .764018 |
| Height emitted | 189 | 111 | 83 | 96 | 78 | 73 | .744510 | .769274 |

T2 allows incomplete initial assignments. Joint requires successful geometric verification, full instruction agreement on the initial map and actual execution of all issued instructions. A correct rule is scored even if its projection fails. See the [matching and cutting checks](height-drawings-results.md). All drawings returned and all attempted projections completed. Each planner and policy appears in the full table.

## Paired differences in joint passes

The contrasts below use Height emitted minus each control. Confidence intervals are in percentage points from 10,000 resamples of the 325 reference contour groups with seed 1212. There is one fit per policy. These intervals do not capture training variation.

| Control | Gained | Lost | Difference | 95% interval |
|---|---:|---:|---:|---:|
| Direct lookup | 6 | 3 | +0.6 | −0.64 to +1.86 |
| Marginal lookup | 6 | 5 | +0.2 | −1.22 to +1.58 |
| Shuffled emitted | 14 | 4 | +2.0 | +0.19 to +4.10 |
| Height lookup | 4 | 0 | +0.8 | 0.00 to +1.78 |

All ten net gains over Shuffled arose on the 184 inputs with identical action streams but different instructions. There were four gains and four losses on the 202 changed layouts. The other 114 inputs had identical commands and drawings. Against Marginal, changing only instructions accounted for three gains and no losses, while different layouts accounted for three gains and five losses. Against Direct the corresponding counts were two and zero, then four and three. The generated outputs determine these groups, so the breakdown is descriptive.

Verified counts tell a different story. Height gained six and lost nine against Direct lookup, and gained six and lost nine against Marginal lookup. Its mean IoU relative to Direct raw fell by 0.002636 (95% interval −0.005756 to +0.000761), exceeding the 0.002 allowed drop in the point estimate. Mean stitch F1 rose by 0.002986 (−0.007728 to +0.014356). Cutting failures fell by five. The prespecified decision requires every criterion to pass.

## What accounts for 111 additional T2 passes?

Follow the registered sequence on each image. Direct raw and Height raw both had zero T2 passes. Attaching lookup to Height and projecting added 105 (+21.0 points, 14.38 to 27.96). Replacing lookup with Height's emitted commands and solving again from raw gained ten and lost four (+1.2 points, −0.55 to +3.18). The total against Direct raw was +22.2 points (15.80 to 28.98). This path attributes 105 of the 111 net passes to lookup with projection. It cannot isolate lookup from the solver within that step. Zero raw passes also make T2 uninformative about differences between raw layouts.

## Coverage and decision

On 111 unfamiliar contours Direct lookup verified two and passed one jointly, versus zero on both metrics for Height emitted, Marginal lookup and Shuffled emitted. Each of these four arms had only one complete match among the 42 new panel graphs and none passed jointly. These unfamiliar structures are drawn from the same source distribution. They do not establish coverage outside the procedural component library.

Retain the original baseline. The matched training comparison supports an effect of using the correct image association against shuffling. It does not establish an improvement over a training lookup, and a larger T2 count alone cannot identify such an improvement. This is a separate development experiment from the frozen 2,000-input comparison.

## Reproduction

Follow the [training, drawing and verification procedure](height-study-replay.md). First eight and full grades begin with `4f5629ba0460067d` and `1fd5c947e5c3e8bb`. To verify the action-stream partition after sealing, use the same server environment.

```bash
set -o pipefail
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_height_overlap "$star" b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9 --extra 5853bf71da026cf0c9c16abec02e65ed7e218824ba771d5d9b87906e4db5384b --grade "$(sha256sum "$star/grade_supervision/all/done.json"|cut -d' ' -f1)" | cmp - reports/supervision_drawing_overlap.csv
```
