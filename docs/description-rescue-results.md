# S342. Some image misses respond to an optional description

[Design](description-rescue.md) · [All strata](../reports/description_rescue.csv) · [Decision](../reports/description_rescue_gate.csv) · [Code](../experiments/structure/description_rescue.py)

The [earlier reader](description-effects-results.md) decoded a layout with its description removed (Silent), present (Caption), or moved to a different described garment (Shift). The weights and image stayed fixed. We replayed its topology scores against the original reference for each design. All 500 cases stay in the table, including 112 outside the description query and 51 without usable text.

| Image condition | Designs | With text | Graph Silent → Caption | Gains / losses | Shift | Signed sewn order Silent → Caption | Exact contour Silent → Caption |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 500 | 337 | 301 → 326 | 42 / 17 | 250 | 287 → 316 | 180 → 206 |
| Five image readers missed | 116 | 80 | 14 → 19 | 12 / 7 | 11 | 11 → 19 | 8 → 11 |
| Unfamiliar graph within misses | 30 | 20 | 0 → 2 | 2 / 0 | 0 | 0 → 2 | 0 → 1 |

The earlier model could already recover 14 graphs in the selected 116 without any text. Of the 12 that changed from incorrect to correct when the description was restored, ten previously had incorrect panel or stitch totals. Only two had both totals right. Among the 103 where [S339](anonymous-score-gaps-results.md) first excluded the target on a count bound, 11 improved and seven regressed. S339 used different readers and a different objective. These are intersecting sets of designs.

The net gain of five in 116 just reached the training threshold. On all 500 cases Caption still recovered fewer graphs than the current Joint model (326 versus 347). This motivates the [matched reader comparison](description-programs.md). These are development counts under a potentially program-derived text input. A graph match here requires no geometry or command prediction.

## Reproduction

Use the private [S340 paths](design-inventory-results.md#reproduction) after the archived Silent, Joint, S339 and S340 scores. Keep per-image records on the server. Run the following without flags, with `--published`, then with `--full` and `--full --published`.

```bash
python -m experiments.structure.description_rescue "$star" "$paired" "$refs"
```

The pilot receipt begins 935adb5d and full receipt begins 85e27c21. The latter includes all 500 records and both aggregate tables.
