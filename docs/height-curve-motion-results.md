# S252. Changing the shape of a sewn curve under a shared motion limit

[Design](height-curve-motion.md) · [Geometry](../experiments/structure/independent_controls.py) · [Blind proposals](../experiments/structure/draw_height_curves.py) · [Scoring](../experiments/structure/grade_height_curves.py) · [Outcomes](../reports/curve_motion_scores.csv) · [Trial states](../reports/curve_motion_trials.csv) · [Paired changes](../reports/curve_motion_pairs.csv) · [Decision](../reports/curve_motion_gate.csv)

## Which parts of a curve can move?

Each connection in the generated program references two actual edges. The two methods here share every vertex across adjacent edges. For an interior Bézier control *C* with endpoints *A* and *B*, write *z* = (*C* − *A*) / (*B* − *A*) in complex coordinates. Turn moves the endpoints by *u*, *v* and the control by (1 − *z*)*u* + *zv*. Flex makes the latter displacement an independent variable. Both are subject to the same 10 mm L1 movement cap for each endpoint and interior control, measured from the raw drawing throughout. Since Bernstein weights are nonnegative and sum to one, this bounds each curve point's motion at a fixed parameter. Circular arcs translate. A projection floor on the original chord limits collapse, and nonzero Bézier control polygon segments must keep at least 5% of their original signed projection.

We approximate each requested arc length using its gradient at the latest iterate. The next linear program minimizes total L1 displacement from the original vertices and controls plus 100,000 times the sum of nonnegative seam slacks in mm. Each pair uses a single slack for the two sides of the requested interval. We linearize to a 2.98 mm tolerance and measure actual lengths after each step. Both arms have up to five steps. The acceptance threshold is 3 mm. Stationary iterations, new cutting failures relative to either the raw or archived drawing, degeneracies and unresolved steps retain the archived solution. A failed iteration does not prove infeasibility.

## Paired generation

On all 500 [Height drawings](height-drawings-results.md) we retain the emitted commands, mode lookup and equality as three separate policies. A retry is unnecessary when the original projection meets all its own requests. An isolated seam excluded even under [free motion](height-motion-results.md) skips both optimizers. The decisions have no access to the target or to the identity of complete matches. The comparison is between two retries with matched objectives. The archived solver uses different movement and residual costs.

## Results

**Flex and Turn passed exactly the same 80 designs jointly** with predicted commands. Both also verified the same 86 designs. The archived projection had 78 joint passes and 83 verifications. Relative to the archive, Flex gained two joint passes without losing one (+0.40 points, 95% interval 0.00 to 1.28), and gained three verifications with no losses (+0.60 points, 0.00 to 1.63). Intervals use 10,000 resamples of 325 reference contour groups. The matched comparison with Turn gave zero gains and zero losses. The registered five-design improvement over each control failed. Retain the archived solver.

| Method and commands | Own commands satisfied | T2 | Verified | Joint | Cutting failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archive predicted | 143 | 111 | 83 | 78 | 73 | .744510 | .769274 |
| Turn predicted | 157 | 115 | 86 | 80 | 73 | .744506 | .769319 |
| Flex predicted | 156 | 115 | 86 | 80 | 73 | .744536 | .769300 |
| Flex mode | 145 | 107 | 86 | 76 | 73 | .744206 | .764751 |
| Flex equal | 131 | 101 | 72 | 38 | 76 | .742439 | .768765 |

Under Flex the image reader gained five verifications and lost five relative to lookup. It gained four joint passes without a loss. All 500 inputs remain in each comparison. Of 10,096 initial matches under predicted commands, Flex repaired 4,630 violations and introduced 86. At rematching, 456 correspondences were lost and 288 reassigned. Turn repaired 4,634, introduced 86, lost 460 matches and reassigned 286.

## Why more shape variables did not yield more passes

For predicted commands 143 designs already satisfied their requests and 265 failed the isolated outer bound. Both methods tried the same 92 remaining inputs. Turn accepted 14, stopped at a stationary solution on 33, exhausted its iteration budget on 44 and rejected one for cutting. Flex accepted 13, stopped on 25 and exhausted the budget on 54. Neither method produced a new accepted drawing among the 111 unfamiliar contours. There, six designs already satisfied their own requests, 94 were blocked and the remaining 11 trials failed. Of the 42 new graphs, 39 were blocked and three exhausted the Flex iteration budget.

Independent controls expand the geometric search space. Each method follows one sequence of linearizations and may miss a feasible solution. This comparison measures that algorithm, with limited scope to improve the 265 designs excluded before optimization. More fundamentally, it leaves all partners and instructions intact. Just 96 of 500 drafts had a complete correct instruction list under the initial matching. That limits the possible joint passes even for a perfect solver on those drawings.

## Reproduction

Start with the [Height server environment](height-study-replay.md) and completed S245 archives. The blind stage receives only the root directory and checks the digest of the original drafts. The grade stage verifies the complete new archive, checks the original command scores and replays the movement of all candidate curves. On accepted trials it recomputes the initial correspondence and final rematching. Use the commands below for a fresh output or append `--published` to each full call to verify a completed archive.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_independent_controls.py tests/test_turning_seams.py --tb=short
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_draw_height_curves.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_height_curves "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_height_curves "$star" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_height_curves "$star" --full
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_height_curves.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_height_curves "$star" "$paired" "$refs" "$(sha256sum "$star/height_curve_trials/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_height_curves "$star" "$paired" "$refs" "$(sha256sum "$star/height_curve_trials/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_height_curves "$star" "$paired" "$refs" "$(sha256sum "$star/height_curve_trials/all/done.json"|cut -d' ' -f1)" --full
```

Solver `b221bff4`, blind trial `0384c98f`, grade `829b0c72`. First-eight and full trial receipts start with `4a7558ea2fa06cce` and `6d7e3e07ebf61de5`. Corresponding grade receipts start with `f1a3dfb73751f2ba` and `c8158f079f9fa1e7`.
