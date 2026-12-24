# Most of the within-drawing F1 drop follows a change of panel assignment

[Protocol](paired8-panel-switch.md) · [Counts](../reports/panel_switch_counts.csv) · [Paired differences](../reports/panel_switch_terms.csv) · [Code](../experiments/structure/paired8_panel_switch.py)

On the same 500 development inputs, we compared the raw Program output with its own projected drawing. The number of stitches and their endpoints in the program never changed. **The geometric evaluator changed its panel assignment on 133 images.** F1 rose on 39 of those images, fell on 67 and stayed the same on 27. Only one design with unchanged panel assignment lost F1. None of the 27 T2 gains, two T2 losses or 76 verified outputs had a changed panel assignment. Stable addresses are already a condition for verification, so this last overlap is partly structural.

For each changed map we evaluated the edge matcher on the original and final coordinates under both assignments. The two diagonal cells reproduced the archived endpoint addresses. We reused archived matches when both panel maps agreed. Allocating the effects equally across the two orders gave the following mean changes. Intervals are paired 95% development intervals.

| Same drawing, projected minus raw | Panel assignment | Within-panel geometry | Total F1 |
| --- | ---: | ---: | ---: |
| Program Emitted | −.007958 [−.013543, −.002761] | +.001141 [−.000316, +.003206] | −.006818 [−.012632, −.001192] |
| Geometry Procedure | −.007095 [−.011804, −.002520] | −.000549 [−.001897, +.000348] | −.007644 [−.012515, −.002921] |

For Program, switching the panel map first cost .007888 and switching it last cost .008029. The effect persisted when correct flip was required (−.008118). For Geometry, 129 assignments changed, with 30 F1 gains and 60 losses. None of its 30 T2 gains, one loss or 76 verifications changed assignments. Counts refer to the same adapter before and after projection.

The [full comparison](stitch-f1-loss-results.md) includes another −.017001 between independently generated raw drawings. This experiment explains the projection component only. It does not prove that the initial panel assignment is the right one or that preserving it will improve the final design. The projected coordinates can legitimately make another panel closer. The next [blind comparison](blind-panel-retention.md) uses the two generated drawings alone to detect instability without consulting target geometry.

## Replay

Use the [8B paths](paired8-direction-results.md). First eight d9d2bb72dbcd02decfb26fae0e338d36ae57dad8a4cc6a83f363f5fb225aa177, full 1c4b6f5877295a38357628df98196c47fb725781b4db943899bad1ae21dece56. Omit `--published` for fresh records.

```bash
"${cpu[@]}" -m experiments.structure.paired8_panel_switch "$val" "$addr" "$refs" "$star" --published
```

The [blind comparison results](blind-panel-retention-results.md) quantify changes in correspondence, cutting failures and individual seam repairs.
