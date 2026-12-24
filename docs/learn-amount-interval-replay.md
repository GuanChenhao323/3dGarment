# Reproducing the multiplier interpolation test

[Protocol](learn-amount-interval.md) · [Calibration data](../experiments/structure/interpolation_examples.py) · [Loss functions](../experiments/structure/fit_amount_interval.py) · [Autonomous prediction](../experiments/structure/predict_amount_interval.py) · [Grading](../experiments/structure/grade_amount_interval.py)

Use the [S205 environment](sewn-spacing-replay.md) with both S213 predictions and the S214 result archive. The training table never reads any S214 decisions. Prediction loads only the generated drawings, S213 candidates and training weights. The grade opens the reference programs and S214 record after prediction. The 13 S212 cases are a diagnostic subset used only in the grade.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_interpolation_examples.py --tb=short
for part in small full;do
 extra=()
 if [[ "$part" == small ]];then extra=(--small);fi
 taskset -c 27 "${cpu[@]}" -m experiments.structure.interpolation_examples "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/$part" "$vectors/$part" "$vectors/signed_a9dc136e/full" "$star" "$v/../features" "${extra[@]}"
 date
done
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_fit_amount_interval.py tests/test_predict_amount_interval.py tests/test_grade_amount_interval.py
for i in 1 2;do
 taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_amount_interval "$star" --small
done
taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_amount_interval "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_amount_interval "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_amount_interval "$star" "$paired" "$refs" "$(sha256sum "$star/predict_amount_interval/all/done.json"|cut -d' ' -f1)"
```

The second small fit checks the four parameter dictionaries tensor by tensor. A replay checks the example matrix and final weights before using any existing receipt. Append `--published` to prediction and grading when reproducing published results. As in S213, the same images underlie the two residual predictors. The first four proposals are Original, Fixed, Lookup and Geometry. The last two are Cells and Projected in that order.

The private table records two indices (design and stitch), six candidate values, three contextual inputs, and the training multiplier and receiving length. At fit time only the nine middle columns are forwarded to the network. Four-input controls exclude the two image candidates from both their inputs and their interpolation. The mean-error and tolerance estimators of each width start with the same parameters. Validation uses no calibration target. Rejections and incorrect sites never receive a complete-program pass.

The 128-design pilot contained 788 reference gathers. Training queries with a correctly predicted gather and donor contributed 125 rows. The retrieval bank contained 609 gathers on separate designs. The pilot receipts were `b31d5b2274f2f2b4a44175c526a6f1bf26a93e14457aa0546c3aa38268561ae3` for examples and `4ec55787cd069405db10fe6a0303b6fc6ee7ef4288b957b133c9a7ef2b857c16` on both fits.

The effects table uses six-input Tolerance minus the named comparison. For complete programs the difference is stored in millionths of a proportion. For errors it is in millionths of a millimetre. Positive changes favor Tolerance for counts, negative changes favor Tolerance for error. A signed order is one resampling unit in the grouped interval.

### Independent calculation after prediction and grading

Use [the separate implementation](../experiments/structure/check_amount_interval.py) for an independent forward pass with NumPy. It reconstructs the six inputs from the two S213 runs, loads the four final weight dictionaries and checks every estimate to absolute tolerance 1e-12. On the 70 correct-direction designs it rereads the declared donor, target ratio and actual receiving arc, then checks hits and mean error. For each request with estimate v it intersects the possible correction factors in [max(1.1, r(1 − 3/y))/v, min(3, r(1 + 3/y))/v] across the design. A zero-length receiver uses [1.1/v, 3/v]. This diagnostic allows leaving the input interval, uses the reference at every seam and leaves all four trained models unchanged.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_check_amount_interval.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.check_amount_interval "$star" "$paired" "$refs" "$(sha256sum "$star/grade_amount_interval/all/done.json"|cut -d' ' -f1)"
```

Use `--published` to recheck a sealed run.
