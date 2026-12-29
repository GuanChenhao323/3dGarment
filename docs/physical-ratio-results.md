# S296–297. Which changes in gather amount survive drawing?

[Training protocol](physical-ratios.md) · [Signed recovery](../reports/ratio_signed_scores.csv) · [Paired changes](../reports/ratio_signed_pairs.csv) · [Decision](../reports/ratio_signed_gate.csv)

## Recovery at fixed operation types and donors

The physical loss improved complete signed recovery by one design over conventional supervision on the same 500 Height layouts. Three designs became correct and two became incorrect. The difference was +0.20 percentage points with a paired 95% interval of −0.44 to +0.91 across 325 reference contour groups.

| Reader | Full programs | Recovered from 38 without a grid solution | Recovered from 48 selection errors | Lost from 122 successes | Minimum edits |
|---|---:|---:|---:|---:|---:|
| Shared | 122 | 0 | 0 | 0 | 1,305 |
| Classic | 124 | 1 | 3 | 2 | 1,269 |
| Fixed length | 124 | 0 | 2 | 0 | 1,263 |
| Physical | 125 | 1 | 3 | 1 | 1,277 |
| Physical, snapped | 125 | 0 | 4 | 1 | 1,265 |
| Shared bins with Physical offsets | 122 | 0 | 0 | 0 | 1,301 |

All counts of full programs include the 177 layouts without signed correspondence and the 115 with incorrect roles as failures. Edit counts cover only the 323 signed layouts. The [earlier diagnostic](mixture-windows-results.md) identified 38 cases where at least one required gather fell outside all representative values. Moving within a bin addressed one such design but cost another success compared to snapping. At the original Shared bins, changing only the offsets recovered no design.

Each new model has 984,735 parameters and saw the same 55,096 training gathers in the same 18 orders. Receiver lengths inform the Physical loss during training only. The validation programs depend on image features, generated structure and predicted donors. Shared also provides the frozen roles, so this test isolates numerical prediction. It does not compare complete systems under equal total training costs.

On the 111 unfamiliar contours Physical recovered six programs compared with five under Shared. For the 42 unfamiliar multigraphs, Height, Repeat and Incident recovered zero each. Address retained one success. None of the four planners gained a new success on these graphs. Neither early allocation criterion fired.

## Projection on the original drawings

[Projection protocol](physical-ratio-projection.md) · [All scores](../reports/ratio_outcomes.csv) · [Paired comparisons](../reports/ratio_outcome_pairs.csv) · [Decision](../reports/ratio_outcome_gate.csv) · [Transition audit](../reports/ratio_transfer.csv)

All eight rows use the same 500 generated Height outlines and stitch partners before movement. Each produced 500 valid outputs without generation, relation or solver failure. The initial spatial correspondence covers every stitch on 189 drawings. Full rule evaluates instructions under this correspondence. T2 can pass on partial matches. Verified also requires a complete, stable correspondence, directed length agreement and a passing cut check. Joint requires verification, all reference commands correct and all issued commands satisfied. The unprojected row is scored with the equality program.

| Program | Full rule | Self pass | T2 | T2 on complete matches | Cut failures | Verified | Joint | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classic | 96 | 149 | 114 | 91 | 74 | 88 | 77 | .7453 | .7691 |
| Physical | 97 | 153 | 116 | 93 | 73 | 90 | 79 | .7451 | .7701 |
| Snapped | 96 | 153 | 114 | 91 | 73 | 89 | 78 | .7451 | .7723 |
| Shared | 95 | 146 | 113 | 90 | 76 | 88 | 77 | .7452 | .7691 |
| Original Height | 96 | 143 | 111 | 89 | 73 | 83 | 78 | .7445 | .7693 |
| Training mode | 92 | 135 | 105 | 86 | 73 | 84 | 74 | .7442 | .7640 |
| Equality | 40 | 127 | 98 | 71 | 76 | 69 | 36 | .7424 | .7688 |
| Unprojected | 40 | 0 | 0 | 0 | 81 | 0 | 0 | .7468 | .7661 |

Physical gained two joint passes and lost none against Classic. The paired 95% interval for the difference was 0.00 to +1.26 percentage points, including zero. The verification, cutting and fidelity safeguards held. **The predeclared joint gate failed.** Against the training mode the difference was six gains and one loss (+1.00 point, 0.00 to +2.14). Against the original Height program it was five gains and four losses (+0.20 points, −0.65 to +1.11). Comparison with equality alone would have suggested a much larger advantage.

Of 10,096 matched stitches, 6,773 initially exceeded tolerance. Physical corrected 4,707 but introduced 74 new violations. Classic corrected 4,691 and introduced 69. Both lost 464 matches on reassignment. Physical changed the identity of another 297 matched stitches and Classic changed 283. Each method reached the 10 mm movement limit on at least one design.

### Which signed changes reached joint success?

This post hoc cross-tabulation links sealed scores for the same generated layouts and does not change the gate. Relative to Classic, three signed gains led to two joint gains. The remaining gain lacked full initial correspondence. Neither of the two signed losses cost a joint pass. The 122 designs with both programs signed correctly retained the same 77 joint passes. Of 373 designs with neither program signed correctly, 11 verified geometrically under each method and zero passed jointly.

Only one of the 38 designs excluded by the old numerical grid achieved joint success with Physical. That case accounts for the sole joint gain over Snapped. Although both recovered 125 signed programs, Snapped instead recovered a different design lacking complete spatial correspondence. Compared with Snapped, Physical reduced mean stitch F1 by .00221. The registered fidelity safeguard compares to Classic only.

On 111 unfamiliar contours Physical passed T2 three times, each with incomplete correspondence. Seven drawings had complete initial correspondence. None passed jointly. On the nested 42 unfamiliar multigraphs a single drawing had complete correspondence and zero passed T2. These results support keeping the spatial and signed measurements separate. Additional resolution alone cannot change a missing stitch, a wrong partner or a failed panel assignment.

## Reproduction

Use [the S286 setup](incident-replay.md) with the archived [S293 predictions](shared-program-mixture-results.md#reproduction) and the original Height drawings and scores. Keep the same single CPU thread, PYTHONHASHSEED=264 and private input bindings. Training code is at b785777f, prediction and signed assessment at e738cef6, projection and scoring at 786fa860, and the post hoc transfer audit at 6bfcc7cc. Run in a new output namespace with the sealed dependencies present. Verify an existing full output by adding `--published` to the full command for that stage.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_physical_ratios.py tests/test_physical_projection.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_physical_ratios "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_physical_ratios "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_physical_ratios "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/physical_ratio_fit/all/done.json" |cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_physical_ratios "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/physical_ratio_fit/all/done.json" |cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_physical_ratios "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/physical_ratio_fit/all/done.json" |cut -d" " -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_physical_ratios "$star" "$paired" "$refs" "$(sha256sum "$star/physical_ratio_predictions/all/done.json" |cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_physical_ratios "$star" "$paired" "$refs" "$(sha256sum "$star/physical_ratio_predictions/all/done.json" |cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_physical_ratios "$star" "$paired" "$refs" "$(sha256sum "$star/physical_ratio_predictions/all/done.json" |cut -d" " -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.project_physical_ratios "$star" "$(sha256sum "$star/physical_ratio_predictions/all/done.json" |cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.project_physical_ratios "$star" "$(sha256sum "$star/physical_ratio_predictions/all/done.json" |cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.project_physical_ratios "$star" "$(sha256sum "$star/physical_ratio_predictions/all/done.json" |cut -d" " -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_physical_projection "$star" "$paired" "$refs" "$(sha256sum "$star/physical_ratio_projection/all/done.json" |cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_physical_projection "$star" "$paired" "$refs" "$(sha256sum "$star/physical_ratio_projection/all/done.json" |cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_physical_projection "$star" "$paired" "$refs" "$(sha256sum "$star/physical_ratio_projection/all/done.json" |cut -d" " -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.trace_physical_ratios "$star" "$(sha256sum "$star/physical_ratio_outcomes/all/done.json" |cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.trace_physical_ratios "$star" "$(sha256sum "$star/physical_ratio_outcomes/all/done.json" |cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.trace_physical_ratios "$star" "$(sha256sum "$star/physical_ratio_outcomes/all/done.json" |cut -d" " -f1)" --full
```
