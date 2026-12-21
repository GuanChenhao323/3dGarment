# When two drawings can realize the same predicted program

**A reference-free choice between two previously trained coordinate heads recovered 86 verified full programs on 500 development images.** The original Free drawing recovered 75 and Direct alone recovered 83. The choice recovered all 11 designs unique to Direct while retaining all three unique to Free. This is a result about complementary drawings. Replacing the predicted instructions with equality just for choosing a drawing retained 85 of the 86 successes when we restored the predicted instructions for execution.

![The effect of drawing choice and rule execution on the same development images](../paper/placement_choice.svg)

## Fix the discrete design

Every input uses the [Coupled multigraph and Partners layout](contact-image-results.md). Free predicts directed vectors and balances each boundary. Direct uses the independent Receiver vertex head with its shared-message path disabled. The two decoders have different training histories. We checked that the generated geometry records agree after removing only vertex positions, including curve tokens, stitch addresses and orientation. Both receive the same predicted, modal and equal rule lists. Each projection is bounded by 10 mm relative to its own raw drawing. Comparing generators permits their original positions to differ. This comparison cannot be interpreted as a 10 mm repair of Free.

For each candidate, project the chosen requests and measure all their residuals. Keep Free if it satisfies every request. Otherwise switch to Direct only if Direct meets every request and passes the cut check. No target matching, reference length or true partner determines this decision. The choice cannot lose a Free success on the joint endpoint, because that endpoint already requires satisfying every request. It can lose a geometric verification where the model specified a wrong request. A complete independent check includes initial matching and rematching. T2 alone permits incomplete matches.

| Drawing with predicted execution | Direct used | T2 | Verified | Full program verified | Cut failures | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 0 | 116 | 78 | 75 | 67 | .741835 | .760736 |
| Direct | 500 | 147 | 89 | 83 | 66 | .741622 | .756783 |
| Choose by predicted requests | 70 | 146 | 89 | 86 | 63 | .741603 | .761544 |
| Best of either with reference access, per endpoint | — | 148 | 93 | 86 | — | — | — |

The automatic choice gained 30 T2 passes and lost none relative to Free. It gained 11 verifications and 11 verified full programs, with no loss on either (+2.20 percentage points, 95% interval +0.88 to +3.84). Intervals use 10,000 paired bootstrap draws of the 325 contour groups. Mean changes were −.000232 IoU and +.000808 stitch F1. Complete initial matches fell from 180 to 179. The joint count reached the upper bound for these two drawings on this cohort. Four additional geometric verifications remained possible. Direct alone passed T2 one more time than the automatic choice. The [adoption criteria](alternative-placement.md) were relative to Free. We retain both outputs and the automatic choice for development.

[All counts](../reports/placement_scores.csv) · [Intervals](../reports/placement_pairs.csv) · [Upper bounds](../reports/placement_pool.csv) · [Decision](../reports/placement_gate.csv)

## Fix the choice or fix execution

We [crossed the two decisions](placement-choice.md) after observing the result above. Each cell counts designs passing independent verification and complete program recovery and execution. Rows hold the selected geometry fixed across all columns. Columns keep execution fixed across all selectors. Shift selects Direct as often as the predicted selector but uses the decision for the next image. Reverse starts with Direct and gives Free the fallback role.

| Selection | Direct used | Execute equality | Execute mode | Execute predicted |
|---|---:|---:|---:|---:|
| Predicted | 70 | 39 | 71 | 86 |
| Mode | 50 | 39 | 71 | 84 |
| Equality | 54 | 39 | 70 | 85 |
| Reverse | 495 | 37 | 68 | 83 |
| Shift | 70 | 35 | 64 | 77 |

With predicted execution fixed, selecting by predicted instructions gained nine successes over Shift. It gained just two over mode and one over equality. This failed the five-design criterion for crediting the predicted selector specifically. On the drawings chosen by the predicted selector, executing the predicted instructions versus the mode gained 15 verified full programs and lost none (+3.00 points, +1.52 to +4.70). T2 gained 16 and lost five. Geometric verification alone gained six and lost seven. The same comparison on mode-selected drawings gained 13 verified full programs but lost three net geometric verifications. We find a difference in recovery and execution of intent and no clear geometric advantage over the mode. These comparisons reuse development images and cannot establish the reserved hypothesis.

[Crossed scores](../reports/placement_cross.csv) · [Paired changes](../reports/placement_cross_pairs.csv) · [Decision](../reports/placement_cross_gate.csv)

## What changed in the earlier failure groups?

The [13 failures of T2 with complete geometric matches](turning-seams-results.md) contributed ten of the eleven newly verified programs. The remaining gain occurred on a training-unseen contour. This yields just one verified program in 111 unseen contours and zero in 42 unseen multigraphs. Both heads failed to obtain a complete geometric correspondence on each of the ten previously unmatched exact programs. Direct changed the panel assignment on four of those ten inputs.

We repeated the [minimum-cost panel test](placement-costs.md) on these ten. Restricting matches to compatible signed structures always increased the sum of centroid-aligned panel Chamfer distances. Median increases were 4.928 mm on Free and 5.756 mm on Direct. Direct reduced the gap on seven designs and increased it on three. The median of each group need not order the same way as the paired changes. Requiring the program as well as structure added no cost on these cases. Using the reference structure to choose a compatible panel permutation and then the original geometric edge matcher recovered instruction correspondences for all ten. This does not imply ten feasible drawings. None of the original outcomes were updated. The remaining problem calls for joint supervision of the shapes of panels with different sewn roles.

[Assignment costs](../reports/placement_costs.csv) · [Cost changes](../reports/placement_conflicts.csv)

## Replication

Start with the [research server variables](heldout-choice-replay.md#commands-on-the-research-server), the relations and fit paths from [S27](contact-image-results.md#reproduction), and completed Coupled and Partners archives. Each case file is keyed by rank. Preserve training features, predictions and references under the private server paths. The following order keeps coordinate outputs separate from independent evaluation. Use new output stages for fresh generation.

```bash
s=experiments/structure
twice() {
    "${cpu[@]}" "$@" --first
    "${cpu[@]}" "$@"
}
twice "$s/draw_alternative.py" "${args[@]}" "$relations" "$fit"
twice "$s/grade_alternative.py" "$star" "$paired" "$refs"
twice "$s/placement_costs.py" "$star" "$paired" "$refs"
twice "$s/replay_placement_choice.py" "$star" "$paired"
"${cpu[@]}" "$s/cross_placement_choice.py" "$star" "$paired" "$refs" --published
python -B -m experiments.structure.plot_placement_choice
```

For archived inputs, use the last two commands to verify prior receipts, rebuild all four alternative-placement tables, cross all selectors and regenerate the chart. To recompute blind choices, independent geometry or assignment costs, call the corresponding script with `--published` in place of the two fresh runs. For single designs the [standalone selector](../experiments/structure/choose_placement.py) accepts two prediction entries and a new private output path. Each input is one object with drawing, rules and solutions as produced by the [drawing code](../experiments/structure/draw_positions.py). It requires no reference or scores and returns the selected entry with its head and rule. Its default is the predicted program.

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| Independent vertices | 9862d101 | e0c04b25 | d207ae5d |
| Independent scoring | 11109280 | 2ff9a130 | c27c1d88 |
| Panel assignment costs | 922b6c47 | f1c7fa9c | 6e0d2025 |
| Label-free choices | e84d6fd7 | 3a550979 | 9fdc0027 |
| Crossed results | 5da31fd9 | Reuses both pilots | Recomputes from sealed inputs |
