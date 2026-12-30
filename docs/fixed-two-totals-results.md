# S391. What remains after fixing the panel and stitch counts?

On 42 development cases whose anonymous panel multigraph was absent from training, the original Joint planner recovered seven signed orders. Giving it the two correct totals recovered those seven and seven more. Our [decision rule](fixed-two-totals.md) required at least eight more. We kept Joint unchanged. These are diagnostics on a slot-based planner. They do not evaluate free-form geometry generation or change the reserved test.

![How far the planner gets on each image condition](../paper/recovery_counts.svg)

Each row sorts the same 42 cases independently. The supplied graph includes the names and multiplicity of every contact, making graph recovery automatic in that row. The middle three rows get only the two target totals in addition to the indicated image. Both substitute images are chosen as in [S389](image-rival-margin-results.md).

## Paired comparisons

All 126 assignments were legal. In 12 instances the original optimum already satisfied both totals (9 correct images, 2 neighbors, 1 rotation). The other 114 required a constrained solve under the original 2,000-node limit. Training contained a layout with both totals for 37 targets. Among the five without such a layout the correct image recovered one graph and its signed order.

| Comparison against the correct image with totals | Graph gains / losses | Signed order gains / losses |
|---|---:|---:|
| Original image alone |12 / 0|7 / 0|
| Nearest other image with totals |19 / 2|13 / 1|
| Image shifted 250 positions with totals |20 / 0|14 / 0|
| Original image with named graph |0 / 22|0 / 11|

Gains favor the correct image with totals. Both image substitutions cleared the six-order margin. Neighbors can repeat across targets. The margins measure sensitivity to image content after fixing garment size in counts. They do not isolate the visual cues behind each seam.

For each view subtract the best score under the target named graph from the best score under the two totals. The named graph is a stronger restriction. At tolerance 0.0001 nats, the deficit was positive on 24, 40 and 42 targets for the correct, neighbor and shifted images respectively. Median deficits were 0.769, 243.614 and 543.169 nats. The correct image had a smaller deficit than the neighbor in 38 comparisons, a larger one in three and one tie. It had a smaller deficit in all 42 rotation comparisons. An anonymous graph match can still incur a deficit because the scoring restriction fixes names.

## Where the correct image first loses the target

Of 42 cases, 14 missed the number of distinct panel pairs excluding self seams. Seven more had that count but connected the wrong panels even allowing renaming. One further case misplaced a self contact. All 20 remaining graphs passed the multiplicity check. Six lost the signed boundary order. Of the remaining 14, two recovered operation types and donor sides, and neither recovered all amounts within tolerance. Separately, nine passed exact contour matching. Of 14 cases with unfamiliar external adjacency, four passed graph matching, three signed order and none the operation types.

This locates 21 of 22 graph failures at the level of external contacts. The next useful comparison would separate knowing the number of distinct external pairs from knowing their identities. Even with the named graph supplied only three cases pass donor assignment. Recovering connectivity alone leaves a separate question about operation supervision.

## Verification and replay

The [score table](../reports/two_totals_scores.csv) and [paired table](../reports/two_totals_pairs.csv) aggregate a private 500-row archive. Only the 42 selected rows enter the main comparison. The [audit](../experiments/structure/check_two_totals.py) checks input bindings, coverage, totals, objective values and grades. It uses direct multigraph isomorphism including isolated vertices and self seams and regenerates both tables. It does not repeat branch and bound.

Use the environment, receipt function and diag array from the [S389 replay](image-rival-margin-results.md#reproduction) with the same sealed inputs. For a new run execute the pilot first, then the [full search](../experiments/structure/fixed_two_totals.py). For a saved run use the last command alone. To repeat the search against a sealed run add `--published` to the corresponding search command.

```bash
python -B -m experiments.structure.fixed_two_totals "${diag[@]}"
python -B -m experiments.structure.fixed_two_totals "${diag[@]}" --full
python -B -m experiments.structure.check_two_totals "${diag[@]:0:10}" "$(receipt fixed_two_totals)" --published
```

| Stage | SHA-256 of done.json |
|---|---|
| Pilot | `a22abc38e14deaea399edbdea1989c417ab8488394ad29d177a9723132cd6343` |
| Full | `0b597699e531805eb87507c162fdc5a8b4ace10aecbde9b3c82509dc05dcd564` |
