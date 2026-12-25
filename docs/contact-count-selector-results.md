# S231. Image counts recover some missing orders at a larger cost elsewhere

[Protocol](contact-count-selector.md) · [Fit](../experiments/structure/fit_contact_counts.py) · [Selection](../experiments/structure/select_contact_counts.py) · [Grading](../experiments/structure/grade_contact_counts.py) · [Scores](../reports/contact_count_scores.csv) · [Paired changes](../reports/contact_count_pairs.csv) · [Decision](../reports/contact_count_gate.csv)

Among 301,662 stitches on 10,000 training patterns, 181,942 were the first contact on an unordered pair of panels and 119,720 were further stitches on that pair. There were 87 different totals, 62 contact counts and 44 extra counts. Direct predicts only the total. The Joint readout trains three classifiers with a shared hidden layer. Parts scores a proposal by the product of its two predicted component probabilities. Sum marginalizes over splits of the same total. Auxiliary scores the total head of the Joint readout. These estimates share frozen image features with the planner. The new selectors had no access to votes or references. Grading joined the sealed decisions with the previous control scores.

## One proposal per image

All rows use the [Distinct list](count-frontier-results.md). The last two columns are selected subsets of the same 500 images. New denotes the 20 where Distinct alone covered the signed order compared with Original. Unsupported denotes the 11 of those 20 whose correct count received no vote from the nine models.

| Selector | Changes to first | Right count | Signed / 500 | Complete program | Signed / 111 unfamiliar | Signed / 42 novel | New / 20 | Unsupported / 11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint first |0|327|301|100|29|4|0|0|
| Nine votes |58|339|311|100|28|5|2|0|
| Direct |151|312|289|101|15|1|7|4|
| Auxiliary |149|316|292|99|24|3|7|4|
| Parts |147|300|282|99|16|3|9|5|
| Sum |177|298|275|98|13|3|9|5|
| Training prior |297|187|177|65|14|4|6|3|
| Rotated image |376|101|93|28|9|2|4|2|

With Parts, 23 images gained a correct signed order relative to first and 42 lost one. The paired change was −3.8 percentage points (95% image bootstrap interval −7.0 to −0.8). Direct gained 30 and lost 42. Relative to voting, Parts gained 19 but lost 48 (−5.8 points, −9.0 to −2.8). It also lost one complete program in total. On Original and Degree the same Parts selector reached 280 and 278 signed orders. The larger Distinct list coverage gave limited benefit under this selector.

Parts beat the shifted-image control by 189 signed orders overall, but the training prior alone found three of the 11 unsupported cases. Five successes on that small selected group cannot establish generalization. The decision requires both recovering missing orders and preserving earlier successes. Only the first condition passed. Do not use these readouts alone to redraw the patterns. The [score interpolation bound](count-score-bound.md) tests whether a global tradeoff can meet both requirements.

## Replay

Use the [frozen CPU environment](sewn-spacing-replay.md) with the [voting archives](count-vote-results.md#replay) present. Both pilot fits must have identical parameter tensors and training histories. Prediction checks the training and candidate hashes. Run the grading stage only after all prediction receipts are complete. For a published replay add `--published` to the selection and grading modules.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_fit_contact_counts.py --tb=short
train=(taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_contact_counts "$ft" "$data" "$serial" "$plain" "$paired" "$star")
"${train[@]}" --small
"${train[@]}" --small
"${train[@]}"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_select_contact_counts.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.select_contact_counts "$ft" "$data" "$serial" "$plain" "$paired" "$star"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_contact_counts.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_contact_counts "$star"
python -B -m pytest -q -p no:cacheprovider tests/test_contact_count_reports.py
```

Training `645ff76e` and `fd8214d6`, selection `c46c0132` and `249c58b0`, grading `fe2e58a9` and `a32d54ca`. The private training archive holds the complete checkpoint hashes and the label checksum.
