# S494–495. Are the missing numbers among the model's proposals?

[Center protocol](contact-centers.md) · [Audit](../experiments/structure/contact_centers.py) · [Counts](../reports/contact_centers_scores.csv) · [Range protocol](ease-range.md) · [Training](../experiments/structure/fit_ease_range.py) · [Predictions](../experiments/structure/ease_range_draw.py) · [Grading](../experiments/structure/grade_ease_range.py)

## Candidate support and the source of the regressions

Reconstruct the four continuous center vectors on the [S492–493 outputs](contact-mixture-results.md). The diagnostic requires one common signed correspondence on each plan, or the original fixed geometric assignment for a drawing. We reproduced the direction, original and Joint indicators on each design. Only the first four numerical policies in the table are independent of the reference. Ease and Gather mean replacing that family alone with Joint. Switch permits the reference to choose between the original vector and the selected Joint vector per panel pair. Menu gives it the four learned centers. Union adds the original vector to Menu.

| Source | Original | Joint | Ease | Gather | Switch | Menu | Union |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both Layout | 127 | 113 | 117 | 123 | 128 | 123 | 132 |
| Pair Layout | 122 | 108 | 112 | 118 | 124 | 119 | 128 |
| Geometry with Procedure | 70 | 67 | 68 | 69 | 73 | 73 | 74 |
| Program with Emitted | 67 | 67 | 67 | 67 | 70 | 71 | 74 |

All four menus fell short of five gains over the corresponding original even under answer-assisted selection. Allowing a separate component per stitch did not add a complete program. On either Height plan policy, changing ease alone explained eleven of the fifteen losses and changing gathers alone explained the other four. Eight lost cases were outside all four center choices. Of the six losses on Geometry, five followed an ease change and one a gather change. Of the three on Program, two followed ease and one a gather. Two of those three had no solution in the menu. We stopped work on selecting among these four predictions.

## Effect of shrinking the ease range

[Full counts](../reports/ease_range_scores.csv) · [Paired changes](../reports/ease_range_pairs.csv) · [Decision](../reports/ease_range_gate.csv)

Across 10,000 training programs, 22,573 ease labels had 101 distinct serialized caps between zero and 0.10 inclusive. The mode 0.05 occurred 4,769 times. The source [harvesting code](../sewable/harvest/hooks.py) includes both small ruffle factors and curve projection allowances. The old model allocated a range up to 0.50. We retrained Joint with the same seed, image order and architecture and reduced its range and scale above the numerical floor by a factor of five for ease. At initialization this left the other outputs unchanged. Joint training could subsequently change the other heads too.

| Source | Original | Joint | Separate | Narrow | Old Joint with new ease | Original with new ease |
|---|---:|---:|---:|---:|---:|---:|
| Both Layout | 127 | 113 | 116 | 118 | 117 | 121 |
| Pair Layout | 122 | 108 | 113 | 117 | 113 | 117 |
| Geometry | 70 | 67 | 69 | 68 | 68 | 69 |
| Program | 67 | 67 | 69 | 69 | 69 | 69 |

All counts retain 500 designs. On Both, substituting only the new ease predictions recovered six of the fifteen previous losses and introduced two more among the designs that originally passed under both methods. The net paired change against Joint was +0.80 points (95% interval 0 to +1.80). The test required eight recoveries and a strictly positive lower endpoint. Full retraining gave 118, still nine below Both Layout (−1.80 points, −3.26 to −0.41).

On the Program drawings, Narrow gained three and lost one relative to the original (+0.40 points, −0.38 to +1.20). Against Separate it gained three and lost three. Keeping the original gather predictions and replacing ease alone gave the same total with two gains and zero losses. This post hoc result does not establish a downstream improvement. Neither generator qualified for projection. Keep the original drawing policies. Future work should test independent evidence about the amount at a given contact, particularly the ease limit, before changing the solver.

## Reproduction

Use the [S491–493 environment](contact-mixture-results.md#reproduction). Run the eight-design pilot and replay, then the full run and replay. Training uses the 128-design pilot and 10,000 training examples. Intermediate arrays and examples stay under the private study root.

```bash
run_stage experiments.structure.contact_centers "$ROOT" "$PAIRED" "$REFS" "$FT" "$TOWER" "$CELLS" "$val" "$addr"
FIT=7ae7b79966dbe6fc4bb0a39fd464d19a5049996252061833620930bc7337a6d7
DRAW=4ec939ee57daf21252ce3875cda422423a8bddf3e6f0d51fcff18d6c1d8e6e9c
run_stage experiments.structure.fit_ease_range "$ROOT" "$PAIRED" "$FT" "$TOWER" "$CELLS"
run_stage experiments.structure.ease_range_draw "$ROOT" "$PAIRED" "$FT" "$TOWER" "$CELLS" "$val" "$addr" "$FIT"
run_stage experiments.structure.grade_ease_range "$ROOT" "$PAIRED" "$REFS" "$val" "$addr" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_contact_centers*.py tests/test_ease_range*.py
```

S494 protocol 599dd724, implementation 29f9511e, tables 4bdaeeeb, full receipt `956ba75ac9007617585a491348a4945b07871733136406cfeeb54685e6823968`.

S495 protocol ac038444, training c9e965ad, prediction aeb0098f, evaluation 22427606, tables 7e792649. Full grade `fd984dd8dada36cb668fbb3d40292c5278ce14584418df6efd1b11e3e6ab2b05`.
