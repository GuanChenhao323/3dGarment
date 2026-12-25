# S225. Correct assignment often leaves one image with the wrong preference

[Plan](paired-role-advantages.md) · [Scoring](../experiments/structure/paired_role_advantages.py) · [Counts](../reports/paired_role_steps.csv) · [Paired differences](../reports/paired_role_steps_pairs.csv) · [Largest drop](../reports/paired_role_drop.csv)

## Four checks on a disputed pair

Take images A and B whose generators produced the exact same actions. Holding the two independently assigned targets fixed, retain only stitches where the required roles differ. Let u be A's mean logit for its own answer minus its logit for B's answer on these stitches. Define v symmetrically. Positive u + v means the model ranks the correct assignment first. For example, u = 2 and v = −1 would pass that test while both images prefer A's answer.

[Winoground](https://arxiv.org/abs/2204.03162) compares two images against two sentences. [Anudeep and Poddar](https://arxiv.org/html/2611.30538v1) distinguish the assignment sum from individual rankings. Our test adds two requirements for generating a sewing program. Each disputed stitch must beat **all** role alternatives, including the third role that is in neither of the two references at that stitch. Both images must also recover the roles at all remaining stitches. These checks concern directed gathers before solving. They omit ease, ratios and geometric validity.

## Results

Of 617 unordered image pairs with identical generated actions, 125 lacked two compatible signed orders. A further 354 pairs had identical required gather masks including directions. The remaining 138 pairs came from 20 generated plans. No complete argmax pair was excluded by a tie.

| Method | Assignment | Individual | Disputed | Complete |
|---|---:|---:|---:|---:|
| Original |115|62|53|43|
| CE |121|83|75|67|
| Independent |122|80|67|64|
| Paired |115|78|65|56|

For Paired, 37 of the 115 correct assignments still left at least one image without a strict preference for its own vector. The four success rates with equal weight per plan were 82.39%, 60.34%, 51.59% and 50.00%. The largest drop of 22.05 percentage points came from requiring both preferences to hold individually. This suggests testing the absolute evidence for one image before further paired training.

Pooled pair counts weight larger groups heavily. Paired produced 56 complete pairs against 64 for Independent. The plan-weighted difference was +0.91 percentage points [−9.09, 13.41]. The sign change and wide interval caution against interpreting pooled pairs as independent successes. In particular, this selected diagnostic cannot overturn the [all-image comparison](paired-role-results.md).

## Replay

Use the [server environment](sewn-spacing-replay.md) after successful [matched-role training and grading](paired-role-replay.md). The input digests must match the prediction and grading receipts. This assessment needs no new fitting or solving. Add `--published` on existing outputs to reproduce the aggregate files.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_paired_role_advantages.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.paired_role_advantages "$star" "$(sha256sum "$star/predict_paired_roles/all/done.json"|cut -d' ' -f1)" "$(sha256sum "$star/grade_paired_roles/all/done.json"|cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_paired_role_reports.py
```

For each image and method, the independent implementation checks the decoder's argmax at every address and the exact directed-set outcome against the archived grade. A strict tie in either comparison fails the individual preference test. The tables retain an explicit flag count for successful argmax pairs excluded at a tie. Each pair enters once. A design can participate in several pairs, so the uncertainty calculation resamples whole generated layouts.

First eight `79dd0cb4`, full `da452a3c`.
