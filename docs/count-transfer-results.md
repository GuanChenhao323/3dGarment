# S322. Three more correct programs led to one additional joint pass

[Transfer protocol](count-transfer.md) · [Scores](../reports/count_transfer_scores.csv) · [Paired effects](../reports/count_transfer_pairs.csv) · [Decision](../reports/count_transfer_gate.csv) · [Reused solutions](../reports/count_transfer_cost.csv)

We kept all 500 previously generated Height drawings, initial correspondences and displacement limits. We used the original Height logits for the placement of operations at any given pair of counts. Aligned alone received the additional trained count head. It selected counts for each Height plan without access to any S314 pairing or reference. Across the two new policies 160 distinct projections needed computation. The rest reused identical solutions. There were no fallbacks, rejections or solver failures. This experiment reuses development inputs.

| Policy | T2 | Complete T2 | Verified | Full rules | Joint | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0 | 0 | 0 | — | — | 81 | .746837 | .766135 |
| Equal | 98 | 71 | 69 | 40 | 36 | 76 | .742428 | .768765 |
| Training mode | 105 | 86 | 84 | 92 | 74 | 73 | .744215 | .764018 |
| Height | 111 | 89 | 83 | 96 | 78 | 73 | .744510 | .769274 |
| Type | 111 | 89 | 83 | 96 | 78 | 73 | .744462 | .769354 |
| Aligned | 111 | 88 | 83 | 99 | 79 | 72 | .744825 | .772244 |

All rows have 189 complete initial matches. Raw has no program. Zeros in its program columns are placeholders. T2 measures the independent seam test. Verified additionally requires complete correspondence, the cut checks and stable matching. Joint adds full command recovery and compliance with the emitted commands.

Aligned gained one joint pass and lost none against Height (+0.20 percentage points, 95% contour interval 0 to +0.61). The predeclared positive lower bound was missed. Independent verification gained one and lost one. T2 gained three and lost three. Compared with training mode, Aligned gained five joint passes without a loss, while independent verification gained five and lost six. A larger joint advantage over Equal also reflects the rule requirement in the endpoint. We retain Height for this comparison.

On 111 unfamiliar contours only seven had complete initial matches. On 42 unfamiliar graphs one did. Aligned yielded zero joint passes in both groups. S321 measured the discrete program on a different planner with a different correspondence test. Its gains cannot be carried over by adding the two sets of counts.

## Failure trace

[First failure](../reports/count_transfer_stops.csv) uses a fixed order, so the categories do not double-count designs. There were 311 incomplete initial matches, 90 remaining wrong programs on complete matches, 19 failures of the independent seam test with correct programs, one subsequent cut or matching failure and 79 joint successes. Of the three newly correct programs, one also passed verification and two failed T2. All 78 previous joint passes remained successful.

The [minimum-motion diagnostic](count-transfer-motion.md) applied the S251 linear program to the 19 residual failures with complete command recovery. It minimizes the largest L1 movement of any vertex, holding stitched chord directions and normalized shapes fixed. Free straight edges may turn. It allows the usual 3 mm seam tolerance and does not model cutting or rematching. This diagnostic does not change the reported solutions.

| Minimum movement (mm) | Predicted instructions | Exact declarations |
|---|---:|---:|
| Up to 10 | 0 | 0 |
| (10, 15] | 5 | 5 |
| (15, 20] | 4 | 4 |
| (20, 30] | 6 | 6 |
| Over 30 | 4 | 4 |

The two newly correct programs that failed T2 required 11.29 and 18.46 mm for the issued instructions. With exact declarations these values were 11.29 and 17.75 mm. All 19 stayed in their respective [motion bands](../reports/count_transfer_motion.csv) under the substitution. This rules out a fix by rerunning the optimizer in this linear family within 10 mm. It leaves open changes to the initial drawing or allowed geometry. The screen applies only to these selected cases.

## Reproduction

Start with [S321](learn-command-totals-results.md#reproduction), the original [Height drawings](height-drawings.md) and the [S251 diagnostic archive](height-motion-results.md#replay). For each line in order, run the eight-case pilot without flags, replay with `--published`, expand with `--full`, then check with `--full --published`. The final diagnostic also runs one eligible case before the pilot. The server records input fingerprints and an ordered identifier for each case.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.execute_command_counts "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_count_transfer "$star" "$paired" "$refs" "$(sha256sum "$star/count_transfer/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.count_transfer_motion "$star"
```

* Projection 8c973bab, pilot e329c293, full a4fd6ca86609126058dcb71f982abc118c5d6cd534952a342fcec2f57d0bb88d.
* Grading d3bcdee9, pilot 635a77bd, full e73183149fdf3a1d5aba68c3817165c3cf6ada9acc48e64825b7d0b73d2ec34e.
* Motion b555f8fa, pilot a772dad6, full dfe527983ca85bbf0952fd7f16deffe4513c719c8c3601d942b514a3b67067e2.

To recover the two extrema in the selected group, read the `radius` and `exact_radius` fields for the two rows with `new == 1` in the verified motion archive.
