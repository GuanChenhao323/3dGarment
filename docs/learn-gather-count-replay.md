# Replaying the garment-level count model

[Protocol](learn-gather-count.md) · [Training](../experiments/structure/fit_neural_gather_count.py) · [Prediction](../experiments/structure/predict_learned_gather_count.py) · [Independent grade](../experiments/structure/grade_learned_gather_count.py)

Use the [server variables](sewn-spacing-replay.md) with [S217](neural-gather-count-results.md) complete. Run each stage only after its predecessor succeeds. The small fit runs twice to check agreement of every weight and history, then the full fit reconstructs its training inputs. Sorted margins and padded score arrays are held only in memory. The two shifted controls wrap within the training and development populations separately. The prediction pilot uses the same 500-image shift as the full run.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_fit_neural_gather_count.py --tb=short
cmd=(taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_neural_gather_count "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star")
"${cmd[@]}" --small
"${cmd[@]}" --small
"${cmd[@]}"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_learned_gather_count.py tests/test_grade_learned_gather_count.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_learned_gather_count "$ft" "$data" "$serial" "$plain" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_learned_gather_count "$star" "$paired" "$refs" "$(sha256sum "$star/predict_learned_gather_count/all/done.json"|cut -d' ' -f1)"
```

Use `--published` for prediction and grading on an existing archive. The inputs in `predict_neural_gather_count` contain predictions only. The grading step opens the sealed reference checks and the supplied-count diagnostic from S217, but only the original scores and design memberships enter these comparisons. The target counts are recomputed by the independent scorer. Do not export the probabilities, features, weights, target orders or per-image records.
