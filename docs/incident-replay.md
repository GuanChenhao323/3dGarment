# Reproducing S286–288 on the development drawings

Use the private [S243 environment](height-routing-results.md#replay) with the original training and evaluation archives. The [common setup](sewn-spacing-replay.md) defines the variables below through `vectors`. Use the research checkout at `44e2d254`. Set `PYTHONHASHSEED=264`, disable CUDA, keep one CPU thread and keep all large outputs under the private home directory. Use a fresh output namespace for a separate repeat or use the existing receipts and replay switches. Preserve the first eight ranks. Only aggregate tables belong in the repository. The training and grading inputs must match the immutable source records.

## S286. Training and structural prediction

[Protocol](incident-training.md) · [Loss](../experiments/structure/incident.py) · [Training](../experiments/structure/train_incident.py) · [Decode](../experiments/structure/predict_incident.py) · [Grade](../experiments/structure/grade_incident.py)

Model weights, image normalization, labels and batch order follow S243. During fitting we can form any proposed local tuple by adding the scores of its panel mask and every bundle touching that panel. A cross-panel bundle enters two sums. A self join enters one. For efficiency the scorer subtracts each group's absence logit and stores only nonempty choices. This removes a constant from every competing tuple at that panel and leaves the softmax unchanged. The implementation tests both the loss and its derivatives against explicit enumeration. The training comparison with Repeat controls for the number of times each bundle contributes to the auxiliary term.

Unlike the [earlier classifier over masks and multiplicities](incident-learning.md), the normalizer uses the exact addressed bundles and the predictor retains the original local logits. A complete predicted layout need not have appeared in the training set. A local configuration can also be new. At inference the original exact-cover constraints force one partner on every sewn edge. All Height plans are decoded again to verify identity with the archived comparison. Earlier archives under `incident_fit` belong to a separate experiment.

```bash
export PYTHONHASHSEED=264
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_incident.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_incident "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_incident "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
sha256sum "$star/panel_tuple_fit"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_incident "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/panel_tuple_fit/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_incident "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/panel_tuple_fit/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_incident "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/panel_tuple_fit/all/done.json" |cut -d' ' -f1)" --full
sha256sum "$star/panel_tuple_plans"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_incident "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_plans/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_incident "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_plans/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_incident "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_plans/all/done.json" |cut -d' ' -f1)" --full
sha256sum "$star/panel_tuple_grade"/{first,all}/done.json
```

## S287. Autonomous drawings

[Protocol](incident-drawings.md) · [Free drawing and projection](../experiments/structure/draw_incident.py) · [Evaluation](../experiments/structure/grade_incident_drawings.py)

A predicted action stream specifies anonymous panels, boundary order, seam partners and flips. Generate all coordinates and curve parameters from the same visual and geometric model for that image. A matching cached stream on the same image permits reuse of its geometry. Reuse a solution only when the commands agree as well. Each intervention starts from the raw drawing. A raw record uses a placeholder for command fields. Ignore its command and joint scores. `strict` means T2 with complete matching. Verification additionally checks directed reference compliance, cutting and stability. Joint additionally requires an independently correct complete command list and satisfaction of the issued instructions. The original reference assignment stays fixed for evaluation of changed lengths. Rematching checks stability separately.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_incident.py tests/test_incident_drawings.py tests/test_height_pipeline.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_incident "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$(sha256sum "$star/panel_tuple_plans/all/done.json" |cut -d' ' -f1)" b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_incident "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$(sha256sum "$star/panel_tuple_plans/all/done.json" |cut -d' ' -f1)" b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9 --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_incident "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$(sha256sum "$star/panel_tuple_plans/all/done.json" |cut -d' ' -f1)" b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9 --full
sha256sum "$star/panel_tuple_draw"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_incident_drawings "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/panel_tuple_grade/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_incident_drawings "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/panel_tuple_grade/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_incident_drawings "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/panel_tuple_grade/all/done.json" |cut -d' ' -f1)" --full
sha256sum "$star/panel_tuple_outcomes"/{first,all}/done.json
```

## S288. Diagnostic with transferred declarations

[Protocol](incident-interventions.md) · [Evaluation](../experiments/structure/incident_interventions.py) · [Fixed S247 implementation](../experiments/structure/height_interventions.py)

Only after both autonomous archives are sealed, supply exact commands on complete initial assignments. For attachment keep the already projected coordinates. For execution return to the raw coordinates. Incomplete cases keep their previous outcomes. Preserve the original order of the 500 images. The difference of paired effects can take values from −2 to +2 per design. Its net therefore need not equal the number of positive differences minus the number of negative differences.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_incident_interventions.py tests/test_height_interventions.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.incident_interventions "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/panel_tuple_outcomes/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.incident_interventions "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/panel_tuple_outcomes/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.incident_interventions "$star" "$paired" "$refs" "$(sha256sum "$star/panel_tuple_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/panel_tuple_outcomes/all/done.json" |cut -d' ' -f1)" --full
sha256sum "$star/panel_tuple_interventions"/{first,all}/done.json
```

## Reading the aggregate reports

In the structural tables, `named` requires correct original addresses and numerical commands. In the geometric tables, the initial correspondence comes instead from independent outline matching. These checks are not nested. The `novel` group of 42 is contained in the `unseen` group of 111. Every per-design difference uses the same arm order as its column labels. Confidence intervals are the 2.5th and 97.5th percentiles of 10,000 paired resamples of whole reference contour groups with seed 1212. Multiply the difference in parts per million by 0.0001 to obtain percentage points. Divide distances in micrometres by 1,000 for millimetres.

For a sealed prediction, append `--published` to its full command to recompute and compare against stored records. The first training pilot and all three 18-epoch fits are checked by source bindings and checkpoint hashes. A fresh fit requires its own output root with the same parent studies.
