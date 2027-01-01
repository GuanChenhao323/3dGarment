# S457. Learning when to accept a proposed change

[Holdout design](heldout-choices.md) · [Feature and decision rules](heldout-acceptance.md) · [Comparisons](../reports/heldout_choice_training.csv) · [Outcomes](../reports/heldout_choice_scores.csv) · [Paired effects](../reports/heldout_choice_pairs.csv) · [Decision](../reports/heldout_choice_gate.csv)

The learned selector using command confidence fixed five graphs and broke five on 500 development images. It left all six opportunities on unfamiliar graphs unused. Retain Height. Neither learned policy reached the criteria for drawing.

## Exposure to actual generator mistakes

We split the frozen 10,000 training records once in file order. A new [Height fit](../experiments/structure/fit_heldout_height.py) used only the first 8,000 for the local options, construction commands, medians, placement bands, image normalization, network parameters and change dictionary. We reused the archived frozen image features. The loader verifies prior file provenance but the previous trained network does not supply features to this fit. All 18 epochs used the original batching and optimization rules. The 128-design pilot reproduced both recorded losses and routing. Full training covered 241,811 stitches and supplied 2,244 distinct Whole actions.

After restoring the checkpoint and reproducing the held-out logits, we [generated](../experiments/structure/draw_heldout_height.py) the original plan and up to three alternatives for each of the final 2,000 training images. Only after sealing the list did we read the suffix references for grading. No suffix design ID appeared in the prefix. This split estimates selection behavior on mistakes from a smaller fit. It cannot supply a generalization estimate for the reserved test.

| Cohort | Graphs initially correct | Graphs available | Attempts | Feasible | Gain | Loss | Tie | No feasible alternative |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training suffix, 2,000 | 1,267 | 1,412 | 5,803 | 4,337 | 152 | 2,532 | 1,653 | 162 |
| Development, 500 | 331 | 375 | 1,440 | 1,081 | 46 | 655 | 380 | 31 |

The two graph columns and last column count designs. Other columns count attempted or compiled alternatives. A single design can have several successful alternatives. Every initial plan compiled. There were 1,466 infeasible suffix attempts, 359 infeasible development attempts and no node limits.

We [fit three-way regressions](../experiments/structure/fit_heldout_acceptance.py) on the suffix for the probability of a graph gain, loss or tie. The [features](../experiments/structure/acceptance_features.py) include changes to panel masks, counts, addresses and assignment cost. Commands additionally uses the distribution of typed choices conditional on each changed bundle. Shuffle permutes the training outcomes before fitting the same augmented model. Structural still receives the structure scores of a typed generator. This comparison isolates extra evidence at acceptance time only.

## Frozen development lists

The original 10,000-example Height model and its [S455 Whole alternatives](count-transitions-results.md) supplied all development plans. The [selector](../experiments/structure/predict_heldout_acceptance.py) kept the original unless the largest predicted gain probability minus loss probability exceeded 1e-8. The [evaluator](../experiments/structure/grade_heldout_acceptance.py) used the sealed original grades after the decisions were fixed.

| Policy | Edits | Graph gains / losses | Graph /500 | Signed order /500 | Named program /500 | Graph /111 | Graph /42 | Graph /26 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | 0 | — | 331 | 323 | 77 | 38 | 8 | 0 |
| Structural | 17 | 2 / 3 | 330 | 321 | 77 | 36 | 8 | 0 |
| Commands | 21 | 5 / 5 | 331 | 321 | 77 | 38 | 8 | 0 |
| Shuffle | 0 | 0 / 0 | 331 | 323 | 77 | 38 | 8 | 0 |

Adding command features changed 13 decisions relative to Structural, with four graph gains and three losses. The paired difference was +0.2 percentage points (95% interval −0.81 to +1.27, resampling 325 contour groups). Compared with the original, Commands gained four signed orders and lost six, with no changes in named program success. It changed five plans on the 42 unfamiliar graphs, gaining no graphs and losing one signed order. The shuffled model always abstained. Since choices on 500 have repeatedly informed method development, these intervals are descriptive.

The [independent instruction audit](transition-instructions-results.md) gives a separate reason to stop optimizing graph decisions on this list. Even a correct new graph can have incompatible sewing instructions.

## Reproduction

Use the [S450 environment and run_stage](repeated-presence-results.md#reproduction). All input arrays refer to private research archives. Single thread. Use the original published source and the [S455 archive](count-transitions-results.md#reproduction).

```bash
python -B -m experiments.structure.fit_heldout_height "${inputs[@]}" --first
python -B -m experiments.structure.fit_heldout_height "${inputs[@]}"
python -B -m experiments.structure.draw_heldout_height "$ROOT" --first
python -B -m experiments.structure.draw_heldout_height "$ROOT" --first --replay
python -B -m experiments.structure.draw_heldout_height "$ROOT"
python -B -m experiments.structure.fit_heldout_acceptance "$ROOT" "$PAIRED" 6caebb02d26008217ac1d3b92c0aafd695c130f9c091bd95ff35a299af8c4842 --first
LAYOUT=edda48895323b8050b2c8bb658a211812375590ed6552b6d1848c0fcf0987499
MODEL=dafa6cef949ab0cb97154a7898db51a832ffd8e90f704a5619abba28fe903af3
DRAW=c09271b3eb7de73caa953f7326dc0d24dec2111d1d9a42364645446d33559f9e
python -B -m experiments.structure.fit_heldout_acceptance "$ROOT" "$PAIRED" "$LAYOUT"
run_stage experiments.structure.predict_heldout_acceptance "${inputs[@]}" "$MODEL"
run_stage experiments.structure.grade_heldout_acceptance "$ROOT" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_heldout_height.py tests/test_acceptance_features.py tests/test_heldout_choice_tables.py
```

The training replay restores the saved model and checks the normalized features, weights and suffix logits. Fitting the selector rechecks the sealed layout hashes, rankings, legal assignments, scores and features. To repeat every integer solve, add `--replay` to the full drawing command. We only repeated the integer search for the pilot. Predictions and independent development grades replay separately.

Split 8ff781bb, fit eb071db3, layouts d87431f9, scoring plan 3ec22d89, selector fit 029515d9, prediction and grading b468dc6e, tables 939e3f97. Model receipt `4bd8cebba93a6a0127a7aa558a18a9b3d53c5aca39831503a382b27ad23f7664`. Evaluation receipt `95fa9c9cd7dca9a397184e7b5512004b9427877924de38de470570c6a77b9585`.
