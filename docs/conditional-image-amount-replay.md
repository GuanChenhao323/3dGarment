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

## Correction and matched replay

The commands above reproduce the **supplementary Projected branch**. Its training and query descriptors are the 1,440-column projection of frozen visual tokens. The [feature source correction](conditional-image-source.md) records why the distinction matters. The following commands reproduce **Cells**, the registered test. Run after the prediction archives above are available. Both depend on identical split and ordered render hashes. Each cell prediction checks every address, the support count and the four nonvisual estimates against the projected archive. Projection here refers to image features. Neither branch invokes a geometric solver.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_conditional_cells.py --tb=short
for part in small full;do
 extra=()
 if [[ "$part" == small ]];then extra=(--small);fi
 taskset -c 27 "${cpu[@]}" -m experiments.structure.conditional_cells "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/$part" "$vectors/$part" "$star" "$paired" "$v/../features" "${extra[@]}"
 date
done
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_conditional_cells "$star" "$paired" "$refs" "$(sha256sum "$star/conditional_cells/full/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.check_conditional_image_amount "$star" "$paired" "$refs" "$(sha256sum "$star/grade_conditional_image_amount/all/done.json"|cut -d' ' -f1)" | diff -u reports/conditional_amount_support.csv -
taskset -c 27 "${cpu[@]}" -m experiments.structure.check_conditional_image_amount "$star" "$paired" "$refs" "$(sha256sum "$star/grade_conditional_cells/all/done.json"|cut -d' ' -f1)" --cells | diff -u reports/conditional_cells_support.csv -
```

The [support check](../experiments/structure/check_conditional_image_amount.py) goes back to the original unclosed stitch order, maps both operands onto target edges, verifies the direction against the program and computes the receiving length after applying the candidate multiplier and undoing the reference gather. It checks each image's six means, counts and success indicators. Movement is the absolute change from Geometry in the same receiving units. Support statistics sum across seams and therefore weight images with more gathers more heavily than the primary analysis. Only aggregate tables are exported.

For the small pilot, training uses the small vector predictor and first 128 training paths. The input normalization statistics come from the full training cache in both cases. The original file name prefix `conditional_amount` denotes Projected. The prefix `conditional_cells` denotes Cells.
