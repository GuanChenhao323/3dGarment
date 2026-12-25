# S235. Seam-specific error costs do not clear the redraw criterion

[Protocol](action-consequence.md) · [Counts](../reports/consequence_scores.csv) · [Paired comparisons](../reports/consequence_pairs.csv) · [Decision](../reports/consequence_gate.csv)

Training used 301,662 seams on 10,000 designs. The additional loss considered the cost of each possible command under an isolated redistribution of the two lengths. CE reproduced S224 tensors on the 128-design pilot and full fit, and all its scores and commands at inference. The four readers shared first plans, image inputs and amount medians. No reader saw target geometry at prediction.

## Matched seam decisions

The geometric assignment covered 10,158 addresses. Another 3,834 generated addresses had no reference match and cannot establish a correct role. Plain and ease columns count false gathers among 8,133 and 763 respective matches. Miss and reverse refer to the same 1,262 reference gathers.

| Loss | Plain | Ease | Miss | Reverse | Correct | Gather on unmatched |
|---|---:|---:|---:|---:|---:|---:|
| CE |85|108|182|54|9729|1252|
| Flat |83|111|188|47|9729|1240|
| Permuted |72|89|206|45|9746|1225|
| Local |67|91|228|42|9730|1166|

Relative to CE, Local saved 35 false gathers and 12 reversals at a cost of 46 more misses. The change in false ease gathers per image was −0.034 (95% plan bootstrap interval −0.087 to +0.009). Against Permuted it was +0.004 (−0.029 to +0.044). The comparison with Flat was −0.040 (−0.084 to −0.009). There is no evidence here that matching each cost to its own seam was necessary. On the selected S233 discordances Local removed 18 of 73 extra requests and kept 66 of 66 useful ones. Those sites do not represent the whole sample.

## Complete designs

Each column uses 500 images. The first uses geometric transfer. The last two use the fixed signed correspondence, including its 199 incompatible cases as failures. These are different assignments.

| Loss | Geometric roles | Signed roles | Signed amounts |
|---|---:|---:|---:|
| CE |173|231|147|
| Flat |169|223|143|
| Permuted |170|228|145|
| Local |172|222|146|

Local gained eight and lost 17 complete signed roles against CE (−1.8 percentage points, 95% interval −3.76 to 0.00, 308 plan clusters). It gained three and lost four complete numerical programs. All four readers scored zero on each complete endpoint for 42 novel graphs. On the 296 separated designs CE and Local both recovered two complete numerical programs. The decision fails on false ease gathers, preservation of CE endpoints and complete signed roles. Keep the current generator. No redraw or execution claim follows from this comparison.

## Replay

Use [the server environment and path definitions](sewn-spacing-replay.md) through the vectors assignment, the [S234 inputs](donor-transition-results.md#replay) and the original training cache. Keep all individual predictions and weights on the server. The second small fit checks replay. On a sealed archive append `--published` to the prediction and grading commands.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_fit_action_consequence.py --tb=short
cmd=(taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_action_consequence "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star")
"${cmd[@]}" --small
"${cmd[@]}" --small
"${cmd[@]}"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_action_consequence.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_action_consequence "$ft" "$data" "$serial" "$plain" "$relations" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_action_consequence.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_action_consequence "$star" "$(sha256sum "$star/predict_action_consequence/all/done.json"|cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_action_consequence_reports.py
```

Fit receipts `ed9b751e` and `6fcd9829`. First eight and all 500 predictions `4d83aadc` and `4ee3792e`. First eight and all 500 grades `1010cbf8` and `f2b35f3d`. Paired deltas and interval limits are scaled by one million per image. For count endpoints a single image can contribute multiple errors.
