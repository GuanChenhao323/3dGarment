# S262. Transferring the numerical fit did not recover the direction gains

[Protocol](branch-axis-transfer.md) · [Blind command transfer](../experiments/structure/predict_branch_axis.py) · [Grading](../experiments/structure/grade_branch_axis.py) · [Scores](../reports/branch_axis_scores.csv) · [Paired changes](../reports/branch_axis_pairs.csv) · [Decision](../reports/branch_axis_gate.csv)

Global [gained 32 directed plans over Height](branch-amount-results.md). An interval check found feasible shared amounts for 31 of them. With actual image input, every tested numerical policy achieved **two complete programs among the 32**. The numerical fit had access only to image features and the generated connection and refinement. It could not change an address, operation type or donor. The scoring pass checked those decisions individually and compared every complete pass with its interval bound.

## What the predictor saw

The frozen [bundle regression](bundle-axis.md) uses 192 hidden features from the earlier Joint planner. Full predicts a vector of log ratios for the chosen training refinement, clipped to its training ranges. Axis projects the regression onto its principal direction with clipping. Shift supplies the next image to the numerical reader only. All conditions retain the original image when selecting the plan and directed decisions. We replayed the class medians exactly and graded only after sealing the new outputs.

| Layout and operations | Median | Mean | Axis | Full | Shift |
|---|---:|---:|---:|---:|---:|
| Global on its own layouts | 118 | 110 | 114 | 114 | 112 |
| Global on Height layouts | 119 | 110 | 114 | 114 | 111 |
| Height on its own layouts | 119 | 113 | 115 | 115 | 113 |

Each cell counts complete signed programs on all 500 images, with a 3 mm tolerance on the reference receivers. On autonomous Global, Axis gained two and lost six against Median, a difference of −0.8 percentage points (descriptive 95% contour bootstrap interval −2.15 to +0.43). Axis gained four and lost two against Shift. The interval for that +0.4 point difference also included zero (−0.58 to +1.45). Neither comparison establishes a benefit from this numerical reader.

On the 32 newly directed plans, Axis increased correct requests at named addresses from 582 to 594. All five policies still reached only four complete programs on the 111 unfamiliar contours and zero on the 42 novel graphs of autonomous Global. The small increase in correct requests therefore did not translate into wider coverage.

## Decision

Retain the original medians. Do not promote Axis to geometric evaluation. The interval calculation identifies room for better selection and gives no guarantee that an image reveals a precise numerical instruction. This transfer tests an older feature representation. A more direct next test is to determine which requests block otherwise correct plans under the best consistent signed correspondence, separating persistent mistakes from cases where a second reader already supplies an acceptable amount. This can distinguish the value of selecting among existing outputs from the need for new numerical evidence.

## Reproduction

Follow [S260](branch-supervision-replay.md) and [S261](branch-amount-results.md#reproduction). Use the same private feature cache and original numerical fit. For a sealed full verification append `--published` to the full commands.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_branch_axis "$ft" "$data" "$serial" "$plain" "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_branch_axis "$ft" "$data" "$serial" "$plain" "$star" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_branch_axis "$ft" "$data" "$serial" "$plain" "$star" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_branch_axis "$star" "$paired" "$refs" "$(sha256sum "$star/branch_axis_draw/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_branch_axis "$star" "$paired" "$refs" "$(sha256sum "$star/branch_axis_draw/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_branch_axis "$star" "$paired" "$refs" "$(sha256sum "$star/branch_axis_draw/all/done.json"|cut -d' ' -f1)" --full
```

Protocol `11187b23`, implementation `b1682986`. Prediction and grading receipts start with `2e71e75218a32177` and `653c247be01e5b30`.
