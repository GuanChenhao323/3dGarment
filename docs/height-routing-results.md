# S243. Placement improved signed order over the two matched readers

[Protocol](height-routing.md) · [Scores](../reports/height_scores.csv) · [Paired effects](../reports/height_pairs.csv) · [Decision](../reports/height_gate.csv)

## What the image generator sees

For each of 75 panel slots and 202 types of panel pair we computed a typical height on the 10,000 flat training layouts after initial placement. The four image windows from top to bottom received 25, 95, 82 and 75 output keys. Each local readout sees 5 by 12 cells from a single render. The [view audit](inventory-views.md) covers both front and back images. Alternatives that would omit a panel or connection see the same window as those that would include it. At inference neither the selected panels nor their true placements are given.

All three trained models use the same global input from four visual regions and the full pixel grid. Height routes the extra local readout according to training placement. Reverse routes it to the vertically opposite window. Mean uses the average embedding of the four windows. Shift takes the local features from the image 250 ranks away at inference in Height. Such a shift can produce inconsistent input. Regional is the prior [Regional Typed fit](regional-programs-results.md) without the added branch. Only Height, Mean and Reverse have matched training architectures.

The 128-image training check covered 3,971 stitches. Each full fit used 2,035,164 parameters, 301,662 stitches, the same initial parameter values and the same 18 epoch orders. Final training losses were 8.254 for Height, 9.090 for Reverse and 9.030 for Mean. We decoded the final checkpoints without choosing an epoch using the development set.

## Independent measurement

![Counts of paired gains and losses and intervals by reference contour](../paper/height_routing.svg)

Graph allows panel renaming and preserves edge multiplicity. Signed also requires cyclic sewing order and flip bits. Exact includes free-edge placement. The final two tests compare the original named stitch addresses, first for complete correspondence and then for all independent instructions including direction and amount within 3 mm. These tests do not require a particular cyclic arrangement of free edges or check the flip bit. This is a vocabulary-based generator and a diagnostic before running a geometry solver.

| Images | Model | Graph | Signed | Exact | All addresses | All commands |
|---:|---|---:|---:|---:|---:|---:|
| 500 | Height | 331 | 323 | 195 | 155 | 77 |
| 500 | Reverse | 314 | 298 | 183 | 142 | 71 |
| 500 | Mean | 317 | 306 | 182 | 145 | 75 |
| 500 | Shift | 123 | 122 | 78 | 61 | 33 |
| 500 | Regional | 324 | 313 | 188 | 146 | 71 |
| 111 | Height | 38 | 32 | 9 | 8 | 4 |
| 111 | Reverse | 27 | 23 | 5 | 4 | 2 |
| 111 | Mean | 31 | 26 | 7 | 6 | 4 |
| 111 | Shift | 4 | 3 | 1 | 1 | 0 |
| 111 | Regional | 35 | 30 | 8 | 7 | 2 |
| 42 | Height | 8 | 6 | 4 | 1 | 0 |
| 42 | Reverse | 3 | 3 | 3 | 1 | 0 |
| 42 | Mean | 5 | 4 | 2 | 0 | 0 |
| 42 | Shift | 1 | 1 | 1 | 1 | 0 |
| 42 | Regional | 3 | 2 | 1 | 0 | 0 |

All five conditions returned a proposal for all 500 images. Compared with Mean, Height recovered 40 signed orders and lost 23 (+3.40 percentage points, 95% interval +0.20 to +6.77). Against Reverse the counts were 44 and 19 (+5.00 points, +1.79 to +8.39). Against Regional they were 39 and 29 (+2.00 points, −1.27 to +5.41). These intervals resample 325 target contour groups. Shift shows sensitivity to the extra input. Its 201 fewer signed orders do not measure the effect of assigning the correct height, since it changes the garment supplying the local evidence.

Height recovered 10,159 named pairs among 14,266 target stitches. Of those, 8,535 had correct instructions, compared with 8,563 under Mean on 10,154 matches. Height missed complete addresses on 345 designs and missed at least one command on another 78. Compared with Mean, the eight complete program gains and six losses give +0.40 points (−1.17 to +2.06). This does not establish better command generation. Height gained three signed orders and lost one against Mean on the 42 new graphs (−4.76 to +14.29 points). Only one of its six successes on signed order recovered all named addresses, and that design missed at least one command.

## Decision

The three preregistered count criteria permit drawing with Height. Evidence for a gain over the historical model, recovery of complete programs and a new-graph benefit remains inconclusive. Test the generated layouts with the same drawing head and solver. The separate [fixed-drawing intervention](height-execution.md) tests the operation prediction pathway alone. These results concern one fit per condition on a repeatedly used development set.

## Replay

Use the single-thread research environment and paths from [the structure study](sewn-spacing-replay.md) through the paired directory. Set `v="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"`. The regional study, paired training source and aligned cached features must be present. Begin in an empty output namespace for new fits. The train script checks and reuses finished checkpoints if present. For verification append `--published` to full generation and grading. No shared dataset writes are required.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_train_height_routing.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_height_routing "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_height_routing "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_height_routing.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_height_routing "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/height_fit/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_height_routing "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/height_fit/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_height_routing "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/height_fit/all/done.json" |cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_height_routing.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_height_routing "$star" "$paired" "$refs" "$(sha256sum "$star/height_draw/all/done.json" |cut -d' ' -f1)"
python -B -m experiments.structure.plot_height_routing
python -B -m pytest -q -p no:cacheprovider tests/test_height_reports.py
```

Prediction replay checks the serialized actions, operations and slot choices. Grading rechecks every historical regional result used in the comparison. The paired tables give differences and interval endpoints in parts per million. The 42 new graphs belong to the set of 111 unfamiliar contours. All 500 are development images. No reserved test cases enter training or grading.

The training receipts begin with `30a56ff7` and `5604f9cb`. First-eight and full predictions begin with `c49ffc3a` and `e4a19b6a`, grades with `ecaad3fb` and `b2fbdc4f`. The full fit identifier is `5604f9cbde30b0f753a97a2a50ed18768871e71b2d7734ab20cb7b2053849872`.
