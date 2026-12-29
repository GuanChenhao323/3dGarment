# Replaying branch-specific supervision

Start from the [Height environment](height-study-replay.md) and the [selected-source controls](source-selection-results.md#reproduction). The latter supply original Height grades only. The new image generator does not select training rows or use the reference-assisted layouts. Keep records, weights, lists and targets under the private server root. Use the same `scripts` and project paths and single CPU thread settings. The commands avoid downloads and shared writes.

## Training check

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_directed_mass.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_branch_supervision "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_branch_supervision "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
```

The test enumerates the accepted labels in a small bank including the two sizes of directed gather. It compares the objective and gradients with their direct calculation. It checks that the auxiliary gradients reach the intended branch. At the first batch in each fit, replay the original loss with identical dropout and require bitwise equality. Check initial weight hashes, class counts and training order against Height. Retain the final epoch only. When a fit receipt already exists the command validates and reuses its checkpoint. For a fresh fit, use an independent private output tree with the immutable parent archives available.

## Generation before scoring

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_branch_supervision "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/branch_supervision_fit/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_branch_supervision "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/branch_supervision_fit/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_branch_supervision "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/branch_supervision_fit/all/done.json"|cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_branch_supervision "$star" "$paired" "$refs" "$(sha256sum "$star/branch_supervision_draw/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_branch_supervision "$star" "$paired" "$refs" "$(sha256sum "$star/branch_supervision_draw/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_branch_supervision "$star" "$paired" "$refs" "$(sha256sum "$star/branch_supervision_draw/all/done.json"|cut -d' ' -f1)" --full
```

The prediction archive stores one plan per reader and an array of operations on the saved Height actions. Changed locations, pairings or modal commands on the frozen layout abort decoding. Each first-eight replay must match. After the first publication append `--published` to each full command to verify the corresponding archive. The final readout uses the private trial ledger rather than a directory search.

## Reading the tables

The reports below count all 500 images and repeat the calculation in two nested subsets. Avoid summing rows across subsets. Use `tests/test_branch_supervision_reports.py` to reconcile the tables.

- [Scores](../reports/branch_supervision_scores.csv) use `own` for each model's layout and `fixed` for the original autonomously generated Height layout. The signed graph metrics allow renaming and a cyclic shift. The named request scores retain the original edge addresses. They ignore the cyclic rematching used for graph scores. A named hit checks the operation type, donor and numerical allowance at the reference receiver.
- [Paired changes](../reports/branch_supervision_pairs.csv) compare Local against the indicated control. Gain and loss sum positive and absolute negative differences within designs. Better and worse count designs. Divide delta and interval limits by one million for mean changes in the original units. For binary outcomes divide by ten thousand for percentage points. The 10,000 replicates resample contour groups using seed 1212.
- [Target transitions](../reports/branch_supervision_changes.csv) sum individual reference seams. Rows give the Height outcome. The five final columns give the Local outcome. The first failure occurs at address, type, donor or requested amount. A corrected address alone can still have an error in any of the next three columns. Target counts exclude unmatched extra predictions, which enter the predicted totals in the score table.
- [Decision](../reports/branch_supervision_gate.csv) applies the [registered criteria](branch-supervision.md) using complete directed programs and the named request counts together.

Protocol `58973432`, training `d9fec28e`, generation and grading `0449f0d4`. The full receipts begin with `a3afcb9253227d8b`, `4f3cfa4706368870` and `f08c40e94ccbd787`. Final training losses are shown to check reproduction. Cross-arm comparison of the auxiliary losses is confounded by the altered targets and branch capacities.

| Arm | Main | Auxiliary |
|---|---:|---:|
| Local | 8.383117 | 2.336596 |
| Global | 7.784710 | 1.067236 |
| Permuted | 8.632145 | 4.638196 |
