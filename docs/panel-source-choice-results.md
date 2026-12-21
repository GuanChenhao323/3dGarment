# Can the predicted seams choose a better drawing one panel at a time?

**Keep the whole-drawing policy.** Ten new mixtures passed the emitted instructions and cutting checks. Independent grading found seven incomplete assignments, two wrong lists and one new verified pattern. The gain of one falls short of the [five-design criterion](panel-source-choice.md). These results use all 500 exploratory development images.

![Reference substitution and blind coordinate choice](../paper/projection_gap.svg)

The [reference substitution](declared-projection-results.md) starts from 84 because a training mode selects the raw drawing. In the main comparison below the predicted list chooses the starting drawing as well as guiding the projection, so the starting count is 86. Only compare rows within each experiment.

## Blind choice before independent grading

The [two image heads](placement-results.md) produce different vertices for the same predicted panels and stitches. For each stitch we test which of the four endpoint source combinations have compatible length ranges in the 10 mm solver family. Where both ends belong to one panel, they share a source. We propagate these restrictions and try up to eight distinct mixtures in deterministic order. Each trial gets the same displacement budget relative to its own raw drawing. The largest change in raw vertex position was 66.504 mm in L1 distance. Changing the proposed drawing is a generation decision.

| Rule used to choose | Already clean | No mixed candidate | Tried without acceptance | Accepted | Joint with same rule, whole → mixed | Joint with Program, whole → mixed |
|---|---:|---:|---:|---:|---:|---:|
| Program | 220 | 228 | 42 | 10 | 86 → 87 | 86 → 87 |
| Mode | 186 | 263 | 42 | 9 | 71 → 72 | 84 → 85 |
| Equal | 182 | 291 | 24 | 3 | 39 → 39 | 85 → 85 |

Program tried 359 mixed candidates. Residuals rejected 327 and cuts rejected 22. No solver failure or generation rejection occurred. We recomputed assignments on switched drawings and kept all original outcomes on the others. On the Program arm, passing the emitted list rose from 222 to 231, with or without a clean cut. One of the ten already satisfied that list but failed the cutting check. Cut failures fell from 63 to 62. T2 rose from 146 to 147, verified geometry from 89 to 90 and joint success from 86 to 87. Mean IoU changed by +.000047 and stitch F1 did not change. The paired joint change was +0.20 percentage points (95% interval 0 to +0.66 from 10,000 resamples of 325 contour groups). Joint successes on 111 unfamiliar contours rose from one to two. All 42 unfamiliar graphs still failed. With Program executed throughout, the predicted selector beat both other mixed selectors by two. Neither adoption criterion passed.

[Search accounting](../reports/panel_source_search.csv) · [All combinations and raw drawings](../reports/panel_source_scores.csv) · [Paired changes](../reports/panel_source_pairs.csv) · [Decision](../reports/panel_source_gate.csv)

## Can a larger search budget reach the target?

We checked the [outcome classes](../reports/panel_source_breakdown.csv) after scoring. Of 42 unsuccessful searches under Program, 41 had further candidates. Only three of those 41 had correct lists on the current assignments. Changing coordinates can change the assignment, so we also evaluated two relaxed matching problems with reference access.

1. For each predicted panel and target panel, test whether their incident sewn endpoints can be paired bijectively with matching type, donor side and amount within the existing 3 mm tolerance. Find a perfect matching between panels with sewn endpoints. Ignore cyclic order, actual geometry and whether the mates agree. Any fully correct assignment must pass. Five of the 41 pass.
2. For each panel pair use the evaluator's actual edge matching on each of the two possible source panels. A pair qualifies if at least one source maps every incident instruction correctly. We still allow any assignment of panels and ignore mate consistency. Three of the 41 pass.

With earlier acceptances kept, increasing the eight-trial cap alone can therefore reach at most **87 + 3 = 90**, below the target of 91. This bound assumes the same raw sources, discrete plan, command list and evaluation protocol. It allows assignments to change. It does not constrain a new generator.

Across all 500, even the first relaxation admits only 118 designs, including four of 111 unfamiliar contours and zero of 42 unfamiliar graphs. The second admits 104, three and zero respectively. The next useful test should change which stitches and instructions are generated together. [Bounds](../reports/panel_source_limit.csv)

## Reproduction

Use the S29 [server environment and drawings](placement-results.md#replication). Prediction takes only the sealed image predictions and split metadata. Pass the reference file only to the subsequent evaluation. On fresh outputs, run the first two stages with `--first` and then without flags, finishing both prediction runs before scoring. To reproduce the published scores on the sealed archives run the following commands.

```bash
s=experiments/structure
"${cpu[@]}" "$s/panel_source_choice.py" "$star" "$paired" --published
for stage in grade_panel_sources check_panel_sources panel_source_limit
do
  "${cpu[@]}" "$s/$stage.py" "$star" "$paired" "$refs" --published
done
python -B -m experiments.structure.plot_projection_gap
```

Revision f72f4bf9 produced prediction receipts c8a9ccdf and a4a76262. Revision 3b8aaed1 produced grading receipts 1455a74a and fa0e5cf1. The independent checks in 89dd3938 reproduce the accepted mixtures from the original predictions before computing failure counts. Revision c1f81b0c adds the two matching bounds. Individual records stay on the server.
