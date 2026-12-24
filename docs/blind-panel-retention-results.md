# Whole-drawing rollback improves F1 but undoes useful seam repairs

[Decision protocol](blind-panel-retention.md) · [Scores](../reports/retention_scores.csv) · [Paired estimates](../reports/retention_pairs.csv) · [Gate](../reports/retention_gate.csv) · [Matched seam check](retention-seams.md) · [Seams](../reports/retention_seams.csv) · [Net changes](../reports/retention_changes.csv)

All three rules see the same generated initial and projected drawings and commands. Assignment restores the initial drawing when a permutation of its panels better matches the projected panels than identity. Nearest restores it if any projected panel is closer to another original panel. Own restores it whenever any requested length remains outside tolerance. The rules see neither the target nor the actual [panel changes](paired8-panel-switch-results.md). An entire drawing returns to its original coordinates, retaining the predicted instructions. We count the 32 Program and 26 Geometry rejections as failures.

## Development outputs on the same 500 images

| Arm | Rule | Restored | Map changes avoided | T2 | Verified | Joint | Own pass | Cut failures | Mean IoU | Stitch F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Program Emitted | Projected | 0 | 0/133 | 108 | 76 | 64 | 156 | 38 | .67116 | .61048 |
| | Assignment | 52 | 40/133 | 108 | 76 | 64 | 154 | 34 | .67169 | .61386 |
| | Nearest | 115 | 70/133 | 108 | 76 | 64 | 154 | 27 | .67229 | .61528 |
| | Own | 312 | 130/133 | 109 | 76 | 64 | 156 | 12 | .67362 | .61768 |
| Geometry Procedure | Projected | 0 | 0/129 | 109 | 76 | 63 | 165 | 28 | .68017 | .62666 |
| | Assignment | 38 | 34/129 | 109 | 76 | 63 | 164 | 29 | .68060 | .63128 |
| | Nearest | 109 | 67/129 | 109 | 76 | 63 | 163 | 26 | .68066 | .63124 |
| | Own | 309 | 127/129 | 109 | 76 | 63 | 165 | 16 | .68154 | .63421 |

Program F1 increased by .00338 [.00119, .00572] for Assignment and .00480 [.00167, .00800] for Nearest. Both lost two previously self-compliant designs. Both missed many actual changes (93 and 63). Neither improved on Own in F1 or verifications. Neither qualified for further testing. Under Own, the Program increase was .00720 [.00167, .01302]. The same rule raised F1 by .00756 [.00286, .01245] on Geometry. No Verified or Joint outcome changed under Own. On Geometry one new cutting failure appeared and 13 disappeared. All intervals are descriptive and paired at design level.

## What gets lost on a restored drawing?

On the original matched stitches a repair moves a failure to a pass or warning under the frozen independent checker. Harm is the reverse. Missing matches and fallbacks do not enter these counts. The seam check followed the whole-drawing results. It reuses the matched transitions before any reassignment.

| Drawing and rule | Repairs retained | Harm remaining | Net repairs | Change vs projection |
| --- | ---: | ---: | ---: | ---: |
| Program projected | 332 | 140 | 192 | 0 |
| Program Assignment | 281 | 85 | 196 | +4 |
| Program Nearest | 232 | 45 | 187 | −5 |
| Program Own | 113 | 9 | 104 | −88 |
| Geometry projected | 259 | 68 | 191 | 0 |
| Geometry Assignment | 237 | 66 | 171 | −20 |
| Geometry Nearest | 177 | 52 | 125 | −66 |
| Geometry Own | 84 | 23 | 61 | −130 |

Own discarded 219 Program repairs and avoided 131 harms across 7,632 original matches. Of 312 restored drawings, 74 had repairs alone, 20 had harm alone, 17 had both and 201 had neither. The net reduction was .176 repairs per image [−.326, −.034 for the signed change]. Of the 88 net repairs lost, 77 were on incomplete correspondences. On Geometry, Own discarded 175 repairs and avoided 45 harms on 7,823 matches, a change of −.260 per image [−.354, −.170]. The total fell by 127 on incomplete drawings and by three on complete ones.

**Decision.** Retain the original projection. Whole-garment acceptance can obscure useful seam repairs on drawings that continue to fail elsewhere. Restricting motion on implicated parts would need a separate experiment with shared endpoints and neighboring constraints checked explicitly. The improvement in assignment-based F1 does not demonstrate more correct instruction prediction.

## Replay

Use the [8B paths](paired8-direction-results.md). Run each stage in sequence, omitting `--published` only on a fresh archive. The first stage checks generation receipts and never loads reference geometry or per-design outcomes. The second binds the complete first archive before joining grades. Each stage replays eight cases before all 500.

```bash
"${cpu[@]}" -m experiments.structure.blind_panel_retention "$val" "$addr" "$star" --published
"${cpu[@]}" -m experiments.structure.grade_panel_retention "$val" "$addr" "$refs" "$star" --published
"${cpu[@]}" -m experiments.structure.retention_seams "$addr" "$star" --published
```

Full receipts for prediction, assessment and seam accounting respectively

```text
d119a6e3231e90ccbd55866be056e912fc8ecbc1d0d22a058b10736aec27aada
4353f74f24671cb3aec34feab5292c141d4036065bafe60692e333968762d732
ea2564942bc7ec16ae7a5accaed439a45abda7857ff05e7809aa77cf41ea4d00
```
