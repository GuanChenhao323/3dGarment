# Reproducing panel-level amount learning

[Plan](panel-amount-training.md) · [Training](../experiments/structure/fit_panel_amounts.py) · [Prediction](../experiments/structure/predict_panel_amounts.py) · [Independent tests](../experiments/structure/grade_panel_amounts.py)

Use the [CPU environment](sewn-spacing-replay.md) with the same prerequisites as [paired role training](paired-role-replay.md). S229 reads the Original arm of S217 without using the fitted role corrections. Run the following stages sequentially. Keep all per-design records on the server.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_fit_panel_amounts.py --tb=short
cmd=(taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_panel_amounts "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star")
"${cmd[@]}" --small
"${cmd[@]}" --small
"${cmd[@]}"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_panel_amounts.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_panel_amounts "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_panel_amounts.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_panel_amounts "$star" "$paired" "$refs" "$(sha256sum "$star/predict_panel_amounts/all/done.json"|cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_panel_amount_reports.py
```

The small fit repeats with exact tensor and loss-history comparisons. It sees 788 labelled requests from 95 designs among 128. The full fit extracts 55,096 requests from 7,089 of the 10,000 designs. The respective numbers of ordered panel pairs with requests are 674 and 46,664. The pilot digest is `74db60f5`. Full training digest `d550b38c` points to the two private final checkpoints.

| Model | SHA-256 |
|---|---|
| Edge | `b991ad1be41595a53ce837c9d57b2f5aa591ce038bbe9e6f93bc5dd4241f35be` |
| Panel | `77533cf529b2d6ee8bbbb31dd56905b193e41b756359312c0f434f287af82167` |

The prediction process reads the model's compiled action sequence and the selected donor directions. It requires exact recovery of the original role probabilities, conditional medians and decoded commands. Grading independently rebuilds the groups from the drawn stitch list. It validates every reference request and checks each arm twice using the existing address scorer and a separate direct calculation. For existing records add `--published` to the prediction and grading commands to verify public outputs. Reported micrometres are rounded after averaging the mean error of each contributing design. The paired table uses parts per million. Divide by 10,000 for percentage points.
