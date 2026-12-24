# Even perfect per-seam selection covers only one of the thirteen amount gains

[Plan](conditional-amount-coverage.md) · [Implementation](../experiments/structure/conditional_amount_coverage.py) · [Bounds](../reports/amount_coverage_bounds.csv) · [Decision](../reports/amount_coverage_gate.csv)

We checked whether the available ratios could satisfy the independent program, allowing the reference to choose among them. All predictions, sites and donors were frozen. The base bank contains Original, Fixed, Lookup and Geometry from [S213](conditional-image-amount-results.md). The full bank adds the two aligned image predictions. The three columns below have identical totals for both banks.

| Population | One source per design | Existing value per gather | Any value in each interval |
|---|---:|---:|---:|
| All 500 |145|146|175|
| Separated 296 |3|4|33|
| All sites and donors correct among those 296, n = 70 |3|4|33|
| The 13 [amount-only gains](amount-stratum-results.md) |1|1|10|

Out of 374 gathers on the 70 designs, the base bank lacked any value within tolerance at 252 locations. Adding both image regressions reduced that number to 237. With continuous interpolation, the number of unreachable requests fell from 118 to 113. All 113 required a larger ratio than any candidate could supply within tolerance. Fixed 1.10 anchors the lower end, so the absence of misses below the interval is partly a property of the bank. On the 54 requests in the 13 gains, the full bank missed 34 with discrete selection and four with interpolation.

These counts are upper bounds on whole **instruction** recovery in the corresponding families. One can select a different value at every address with full knowledge of the target. The values are not inferred from the input and we have not run a solver on the resulting mixtures. Even the intervals leave 37 of the 70 correct-direction designs uncovered. Adding visual estimates did not expand the number of covered programs. This limits the interpretation of their improvements on individual seams.

## Decision and reproduction

The exact choice test missed both thresholds. The interval test cleared both, covering 10 of 13 and 33 of 296. Test continuous estimation inside the envelope of predicted values with no target-side selection. Include interpolation without the two visual regressions since its coverage count is identical.

At d644fe1b the first eight and all 500 records replayed the original individual successes, signed maps and S212 gain identities. The full receipt is `2b6191c060e3258d5988b6a0b57d75f11a21390f8af852e73b469c0a86b571b6`. After [both S213 grades](conditional-image-amount-replay.md) run the commands below. Append `--published` to the second command after the reports are installed to compare with the saved results.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_conditional_amount_coverage.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.conditional_amount_coverage "$star" "$paired" "$refs" "$(sha256sum "$star/grade_conditional_image_amount/all/done.json"|cut -d' ' -f1)" "$(sha256sum "$star/grade_conditional_cells/all/done.json"|cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_conditional_amount_reports.py
```
