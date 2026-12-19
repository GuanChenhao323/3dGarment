# A higher seam pass rate can hide the loss of gathering

[Training and decision](material-choice.md) · [Stage definitions](material-stages.md) · [Count restriction](gather-cardinality.md) · [Code](../scripts/train_material_choice.py)

On one set of 500 generated plans we kept the image, predicted pairs, initial vectors, curve controls and placement fixed. Free is the archived solver pipeline. Measured learns its categories and amounts from training geometry. Median and Declared use the same distribution trained on program declarations. Median chooses the largest role probability and then a median amount. Declared instead chooses the length pair maximizing the probability of meeting a 3 mm residual. All new methods approximate ease as equality when issuing commands. The independent target retains its one-sided tolerance.

## Following a fixed set of seams

Free generated 13,992 stitches against 14,266 reference stitches. We retain its original 10,158 matches across 497 of 500 designs. The 3,834 unmatched predictions and 4,108 missing targets cannot contribute a pass. We also count how many of the 184 initially complete designs pass every length test. No method can gain matches by moving a panel in this analysis. A complete length pass here need not survive cutting or a new assignment.

| Decision | Planned | Closed | Projected | Projected gathers / 1,262 | All projected lengths / 184 |
|---|---:|---:|---:|---:|---:|
| Free | 8,979 | 8,912 | 8,962 | 293 | 118 |
| Measured | 9,051 | 8,964 | 9,019 | 240 | 121 |
| Median | 8,988 | 8,910 | 8,962 | 297 | 119 |
| Declared | 9,080 | 8,990 | 9,042 | 246 | 124 |

[Lengths](../reports/mstage_lengths.csv) · [Paired transitions](../reports/mstage_pairs.csv) · [Designs](../reports/mstage_designs.csv)

Against Free the net gain of 80 after projection consists of 215 gains and 135 losses. Equality contributes +53, ease +74 and gathers −47. Against Measured with identical decision logic, the gain is 23 passes, including six gathers. With privileged knowledge of the target and independent choices, the 195 discrete commands cover 10,135 of 10,158 at the planned stage. Only 23 gathers fall between the available choices or outside their range. This ceiling ignores interactions between adjacent edges. It does not bound the measured lengths after closure.

![Passes by stage and number of gathers correctly located](../paper/material_stages.svg)

**Comparing two decisions under one distribution.** Relative to Median, Declared gains 80 projected passes. Of the 1,275 matched commands where they differ, 644 change whether the edge is gathered, two change only the direction category and 629 keep the direction but change the amount. These groups contribute +83, −1 and −2 net passes. Unchanged commands contribute zero net, despite individual changes caused by shared vertices. The trade-off is already visible at the planned stage.

The [contour bootstrap](../reports/mcheck_clusters.csv) resamples 325 signed contour groups 10,000 times with seed 1212, retaining all 500 designs in the point estimates. Compared with Median, the mean gain in passing stitches per input is 0.160 (95% percentile interval 0.058 to 0.265). Gathers alone lose 0.102 per input (−0.186 to −0.027 for the signed difference). The difference in whole-design length pass rates is +1.0 percentage point (−0.19 to +2.36). These exploratory intervals describe one fitted model and one development sample.

## Why the numerical objective drops gathers

Consider a donor proposed at 300 mm. The condition |uD − R| ≤ 3 accepts a band only 0.02 wide in inverse multiplier u. A flat command can win by satisfying a concentrated equality mass even when the total probability of gathering is larger, spread over many disjoint bands. The decision also permits short edges to satisfy more than one class.

The [probability breakdown](../reports/mcheck_bands.csv) uses the total mass on either gather direction. Among fixed matches, Declared changed 544 Median gathers to flat, including 403 true gathers. It introduced 100 gather commands, only eight at true gather sites. In the subset removed despite at least 0.90 predicted gather probability, 40 of 42 were true gathers. This diagnostic is conditional on matching and the change of decision. It does not establish calibration on every prediction.

## Can we recover sites by keeping the same number of gathers?

**Fixed** holds the Median role and donor and chooses the best predicted pass probability within that role. **Count** retains the Median count per garment and selects the best sites, directions and amounts for the total predicted number of passing seams. Both choices are sealed before scoring. Only planned lengths are tested for these two alternatives.

| Decision | Gather commands on all outputs | True sites located / 1,262 | Correct donor / 1,262 | Gather passes | Total passes | All lengths / 184 |
|---|---:|---:|---:|---:|---:|---:|
| Median | 2,465 | 1,000 | 967 | 298 | 8,988 | 119 |
| Fixed | 2,465 | 1,000 | 967 | 281 | 8,975 | 120 |
| Count | 2,465 | 960 | 928 | 283 | 9,012 | 120 |
| Declared | 1,404 | 605 | 591 | 245 | 9,080 | 124 |

[Choices and outcomes](../reports/mcount_scores.csv) · [Changes](../reports/mcount_pairs.csv)

Count exchanged 221 sites across 106 garments. Against Median, 13 correctly located gathers were gained and 53 lost. Fixed preserved sites but lost 17 gather passes. Neither passed the [decision rule](gather-cardinality.md). We stop these alternatives before a full render. The contrast motivates estimating whether an output recovers the intended operation separately from whether its lengths satisfy a tolerance.

## Reproduction

Use the original feature, anonymous data, serial and plain roots, previous paired readouts, full receiver fit, full Free vector fit, and Joint plan root from the assignment pipeline. All paths are private. The analysis programs operate on sealed drawings and earlier reference archives. For a fresh run create drawings with `--first` and then without the switch before these analyses. For each new analysis use the same two steps in order, completing both passes of command selection before grading the count controls. Published checks follow.

```bash
nice -n19 "$py" -B scripts/material_stages.py "$root" --published
nice -n19 "$py" -B scripts/gather_cardinality.py "$root" --published
nice -n19 "$py" -B scripts/gather_cardinality.py "$root" --score --published
nice -n19 "$py" -B scripts/material_uncertainty.py "$root" --published
python -B scripts/plot_material_stages.py
```

Full receipts start with `4d782850` for the three stages, `7a5e5fe5` for count choices, `f7e2bc10` for scoring and `d8185169` for the exploratory bootstrap. The bootstrap uses existing per-case archives and writes only two aggregate files.
