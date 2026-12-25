# S238. Predicting a curve for each garment did not recover complete requests

[Protocol](garment-curve.md) · [Counts](../reports/garment_curve_scores.csv) · [Gains and losses](../reports/garment_curve_pairs.csv) · [Conditional errors](../reports/garment_curve_errors.csv) · [Decision](../reports/garment_curve_gate.csv)

The 128-design pilot had 788 eligible gathers on 95 designs. Repeated fitting reproduced the four models and training histories. Training used 55,096 gathers on 7,089 of 10,000 designs. The learned coefficients change only the amounts. We recomputed all frozen base scores, medians and decisions, then saved the knots and 2,477 requested ratios per arm on 500 generated plans before grading. Grading reconstructed the decisions and verified the same sites and donors for all readers.

## Prediction

| Model | Complete / 500 | Requiring gathers / 338 | Separated / 296 | Hits / 374 | Mean error (mm) |
|---|---:|---:|---:|---:|---:|
| Original |144|28|2|72|28.565|
| Edge |144|28|2|66|24.999|
| Hidden |143|27|1|71|28.916|
| Shuffle |143|27|1|67|29.660|
| Garment |143|27|1|75|25.804|

The first three columns require compatible signed order, the exact gather set and all correct donors and ratios. The last two concern only the 374 requests on the 70 separated designs with correct directed sets. Errors are averaged by design. A request passes at 3 mm. Edge had the lowest mean error but the fewest successful requests on those designs. Garment recovered three more individual requests than Original and one fewer complete design. The original 116 correct decisions on designs without gathers were unaffected.

Among the 296 separated inputs Garment gained one and lost two against Original (−0.34 percentage points, 95% plan bootstrap interval −1.52 to +0.72, 227 plans). The same happened against Edge. It gained one and lost one against each of Hidden and Shuffle. Each method reproduced four completions on 111 unfamiliar contours and zero on 42 new graphs. None of the three preconditions for redrawing was met. Stop training this family.

## Can the curve represent a successful prediction?

We checked the architecture with reference access after sealing predictions. For a median at bin b the curve value is linear in the left value and eight positive increments. Convert each admissible ratio interval to normalized removed-fraction coordinates. If clipping already enforces one side of the inequality, drop that side. Constrain the remaining linear combinations to the intervals, leaving a small margin inside the head's parameter limits. Maximize a common nonnegative slack. We invert the parameterization, run the resulting nine numbers through the actual floating-point curve implementation and check every decoded request independently.

[S237](amount-order-test-results.md) ruled out 19 of the 70 for any monotone decoder. Among the remaining 51 we constructed passing parameters for **46 designs**. This is a lower bound on what an evaluator knowing the answers can fit with these knots. We make no impossibility claim for the five others. These witnesses select new parameters per image and do not show that one shared network can infer them. They do establish that the curve family alone cannot explain why the trained model passed just one design. Using the original hidden features and the extra projected image vector left whole-design accuracy unresolved. This does not prove a lack of information in the source images.

## Replay

Use the [server path definitions](sewn-spacing-replay.md) through the vectors variable with the frozen S217 and S237 inputs. On published results append `--published` to the prediction and grading module commands. Training checks stored weights and the small replay receipt. The linear solver runs under CPU affinity and a single-thread request. SciPy warns that it forwards the threads option directly to HiGHS. The final acceptance check uses decoded numbers outside the solver.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_fit_garment_curve.py --tb=short
cmd=(taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_garment_curve "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star")
"${cmd[@]}" --small
"${cmd[@]}" --small
"${cmd[@]}"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_garment_curve.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_garment_curve "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_garment_curve.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_garment_curve "$star" "$(sha256sum "$star/predict_garment_curve/all/done.json"|cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_garment_curve_reports.py
```

Pilot and full fit receipts `48fb8c87` and `925b05fa`. First eight and full predictions `9841a5b5` and `34ae9b47`. First eight and full grades `09ebc4ed` and `e66a4f6e`. Paired estimates and intervals are in parts per million. Individual knots, witnesses, weights and case records stay private.
