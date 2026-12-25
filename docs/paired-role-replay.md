# Replaying the matched role losses

[Plan](paired-role-training.md) · [Training](../experiments/structure/fit_paired_roles.py) · [Prediction](../experiments/structure/predict_paired_roles.py) · [Evaluation](../experiments/structure/grade_paired_roles.py)

Use the [CPU environment](sewn-spacing-replay.md) after completing the [neural count baseline](neural-gather-count-results.md) and [within-plan exchange](plan-matched-exchange-results.md). The latter supplies the partition into repeated and singleton predictions for grading only.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_fit_paired_roles.py --tb=short
cmd=(taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_paired_roles "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star")
"${cmd[@]}" --small
"${cmd[@]}" --small
"${cmd[@]}"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_paired_roles.py tests/test_grade_paired_roles.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_paired_roles "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_paired_roles "$star" "$paired" "$refs" "$(sha256sum "$star/predict_paired_roles/all/done.json"|cut -d' ' -f1)"
```

The two small fits require identical parameter tensors and trajectories before the 10,000-image fit is allowed. The recorded means are anchor cross entropy, a zero for the CE-only penalty, independent penalty and joint penalty. Only the selected branch's penalty enters its objective. Pair counts refer to anchors with another eligible design. Several anchors can share the same peer. Among the first 128 training records nine anchors have such a peer. Full training has 4,686 eligible anchors and 301,662 labeled stitches across all 10,000 designs. Non-gathers receive class zero. We use the stored conditional fraction bin of the selected donor even if the original prediction was flat.

For replay of existing outputs after publication append `--published` to prediction and evaluation. The fit commands verify any existing weights and histories without overwriting them. The three branches share their role data, paired examples, batch order and optimization budget. The unmodified Separate head has no additional training.
