# Two drawings raise the verification count, with little separation between sources

[Prespecified comparison for this development analysis](choose_drawing.md) · [Counts](../reports/choose_drawing.csv) · [Paired changes](../reports/choose_drawing_changes.csv)

Each of 500 images already had two independently generated drawings. Geometry uses Procedure, a table fitted to training declarations. Program can use either Procedure or its emitted relations. We chose a drawing before joining its scores. The rule prefers an executable solution, then the lower fraction of its own requests still violated, then smaller initial excess over 3 mm per request, then smaller maximum vertex motion. It takes Geometry on ties. No selection used reference geometry or a reference check.

| Selection | Verified with Procedure on both | Verified with Mixed execution | Joint with Mixed | T2 with Mixed | IoU with Mixed | F1 with Mixed |
|---|---:|---:|---:|---:|---:|---:|
| Always Geometry | 76 | 76 | 63 | 109 | .680168 | .626655 |
| Always Program | 73 | 76 | 64 | 108 | .671157 | .610480 |
| Equal | 83 | 83 | 70 | 121 | .699507 | .646808 |
| Lookup | 86 | 87 | 69 | 125 | .701253 | .648877 |
| Mixed | 86 | 87 | 69 | 126 | .701765 | .650367 |
| Pose | 77 | 76 | 66 | 110 | .697566 | .639438 |
| MixedPose | 83 | 84 | 69 | 122 | .700368 | .649431 |

Mixed execution takes the emitted instructions when choosing Program. The selector labels describe which instructions it consulted for scoring both options. Equal ranks by equality, Lookup by Procedure on both and Mixed by the instructions of Mixed execution. Under Mixed selection and execution 205 Program and 295 Geometry outputs were taken, with ten rejections included. All 111 unfamiliar contours failed verification under every combination. The selection rule incurs two full generations even though we replayed them from cache. A crossed evaluation can also require an additional solve. The comparison with fixed outputs is an increase in inference budget.

## What can be attributed to the source of relations?

Holding Mixed execution fixed, changing selection from Lookup to Mixed changed 68 choices and gained one verified design while losing one. The image-paired difference is 0.0 percentage points with a descriptive 95% interval from −0.6 to +0.6. The frozen decision rule requires a positive difference. We stop this selector. With Mixed selection held fixed, changing execution from Procedure to Mixed gained two and lost one. Its interval runs from −0.4 to +0.8 points.

The two fixed strategies under Mixed execution have a known [union](verification-paths-results.md) of 91. Each verifies 76 with 61 common. Mixed chose the winner in 26 of 30 discordant pairs. Its 12 gains and one loss over fixed Geometry and 14 gains and three losses over fixed Program correspond to +2.2 points each. The image-paired intervals are +0.8 to +3.6 and +0.6 to +3.8 points. Compared with Equal selection, Mixed gained five and lost one in verification, with an interval from 0.0 to +1.8 points. Equal has one more Joint success. Neither a learned-source advantage nor a gain on new contour structures follows from these results.

## Reproduction

Use the [8B paths](verification-paths-results.md#reproduction) and the original direct address archive. Run each script on fresh private output paths or use `--published` on the archived study. Only the second step reads independent scores.

```bash
a="$Large/address_65cde9b2/canonical_fd036c34"
taskset -c 27 "$py" -B "$s/choose_drawing.py" "$star" "$Large/paired" "$Validation" "$a/inputs/generated" --published
taskset -c 27 "$py" -B "$s/grade_choose_drawing.py" "$star" "$a/grade/generated" --published
```
