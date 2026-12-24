# Reproducing the conditional image comparison

[Design and decision](conditional-image-amount.md) · [Predictor](../experiments/structure/conditional_image_amount.py) · [Independent grading](../experiments/structure/grade_conditional_image_amount.py)

Use the [S205 variables](sewn-spacing-replay.md) through `vectors` on the server. The existing image cache, training labels, generated plans and Free vectors remain in place. The first model uses the small frozen Free weights and 128 training paths to exercise the full estimator on eight queries. The second model uses the full Free weights, refits on the 10,000 training paths and seals a new eight-image prefix before finishing all 500. There is no parameter selection on the prefix. The full grade requires the final prediction receipt.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_conditional_image_amount.py --tb=short
for part in small full;do
 extra=()
 if [[ "$part" == small ]];then extra=(--small);fi
 taskset -c 27 "${cpu[@]}" -m experiments.structure.conditional_image_amount "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/$part" "$vectors/$part" "$star" "$paired" "${extra[@]}"
 date
done
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_conditional_image_amount.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_conditional_image_amount "$star" "$paired" "$refs" "$(sha256sum "$star/conditional_image_amount/full/all/done.json" |cut -d' ' -f1)"
```

For a replay append `--published` to both module commands for prediction and scoring, retaining the small flag where present. The scripts check the original file receipts, repeat the saved computations in memory, and compare the grades with the public tables. All task outputs containing sample indices, pixel features or predictions stay in the home directory.

## Interpreting the tables

At one directed stitch let G be the centered local geometry matrix, X the centered image descriptors and y the centered log ratios. Define W = (GᵀG + I)⁻¹Gᵀ. Geometry predicts the mean log ratio plus gWy using the centered query g. The second regression has targets y − GWy and inputs U = (X − GWX) / √1440. Its query is u = (x − gWX) / √1440. The weight vector (UUᵀ + I)⁻¹Uuᵀ is applied only to the remaining log-ratio error. In the rotation control, the same cyclic permutation applied to U also permutes the weights. The tests compare this evaluation with a separate direct regression on explicitly permuted features, including for an odd number of training neighbors.

Counts include all reference gathers under Target, all predicted sites under Requests and only correct sites and donors under Matched. Supported and Usable count predictions with at least eight distinct training neighbors among Requests and Matched, respectively. A Hit requires a correct direction and a request error of at most 3 mm. Complete requires all sites, donors and amounts on an eligible signed order. The mean error comparison includes only the predeclared 70 images. Within each image, average all reference gather errors. Then weight each image equally. Differences are Image minus the named control. The suffix nm denotes millionths of a millimetre, used for storage and comparison with zero. Negative differences favor Image. Rounded intervals do not represent measurement accuracy at that scale.
