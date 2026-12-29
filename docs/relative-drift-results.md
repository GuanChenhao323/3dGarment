# S253. Less local deformation did not preserve the design better

[Protocol](relative-drift.md) · [Solver](../experiments/structure/relative_drift.py) · [Scores](../reports/relative_drift_scores.csv) · [Paired contrasts](../reports/relative_drift_pairs.csv) · [Decision](../reports/relative_drift_gate.csv)

All nine comparisons use the same 500 image-generated Height drawings, including all 311 with incomplete initial assignments. The plans already specify their own stitches. We changed only the way the solver moves these drawings. Archive uses a 10 mm budget. Move and Relative keep that output if it satisfies the selected instructions. Otherwise they retry from the original drawing under one 30 mm cap, falling back to Archive on failure. Neither receives target instructions.

| Allocation | Instructions | Own pass | T2 | Complete and T2 | Verified | Joint | Cut failures | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Archive | Predicted | 143 | 111 | 89 | 83 | 78 | 73 | .744510 | .769274 |
| Move | Predicted | 320 | 142 | 103 | 92 | 85 | 70 | .742250 | .765094 |
| Relative | Predicted | 324 | 144 | 105 | 93 | 84 | 71 | .741571 | .764662 |
| Move | Lookup | 325 | 131 | 97 | 93 | 81 | 70 | .741633 | .753787 |
| Relative | Lookup | 326 | 130 | 97 | 92 | 80 | 70 | .740558 | .757901 |
| Move | Equal | 257 | 158 | 90 | 85 | 37 | 74 | .739347 | .765792 |
| Relative | Equal | 261 | 162 | 92 | 86 | 37 | 75 | .738647 | .763214 |

## Where the extra motion went

Of 357 [predicted retries](../reports/relative_drift_trials.csv), 170 were infeasible in both linear programs. Cutting checks rejected ten Move and six Relative proposals. Neither solver reported numerical failure. On the [same 176 accepted pairs](../reports/relative_drift_common.csv), Relative reduced mean worst normalized chord change from 0.5825 to 0.1716 and its maximum from 3.7990 to 0.5118. The mean sum of vertex movements rose from 476.5 to 578.5 mm, while the mean maximum motion fell from 29.37 to 28.78 mm. A lower maximum across the edges can therefore coexist with more total movement.

Across 500 designs, Relative lost one joint pass to Move and gained none. Its mean IoU decreased by .000679 (95% contour-group interval −.001369 to −.000042). Relative gained four joint passes over lookup and lost none (+0.80 points, interval 0.00 to 1.78). Independent verification gained seven and lost six. Relative to Archive, six extra joint passes came with IoU and F1 losses of .002940 and .004612, both beyond .002. Keep the original baseline. A wider envelope with different objectives cannot establish improvement at 10 mm.

Both wider policies with predicted instructions verified and jointly passed two of 111 unfamiliar contours, up from zero. Both satisfied their own instructions on ten of 42 new graphs, yet neither verified a single new graph. The raw correspondence was complete for only one of those 42 and no full instruction list was correct. Larger motion cannot repair that missing information.

## Why forced equality won on T2

The [source replay](../experiments/structure/audit_relative_drift.py) is exploratory. We added it after seeing the T2 outcome. It uses the same fixed initial map, retains the original T2 test and checks both sides of every discordant pair. [Reference transfer](../sewable/eval/sewability.py) copies independent requests where the predicted seam maps to a declared reference seam. Otherwise it checks the predicted seam as equality. A missing reference stitch has no counterpart to check. A design needs at least one match here. Coverage and the stability of the post-solve correspondence enter separate measures.

| Relative at 30 mm | Images | Predicted passes | Equal passes | Only predicted | Only equal |
|---|---:|---:|---:|---:|---:|
| Complete initial match | 189 | 105 | 92 | 23 | 10 |
| Incomplete initial match | 311 | 39 | 70 | 5 | 36 |
| All | 500 | 144 | 162 | 28 | 46 |

For **23 of the 46 equality-only T2 wins**, the predicted output failed exclusively on unmatched seams checked by default as equal. Another ten involved both matched and default checks. Thirteen failed only on matched seams. All 28 losses for forced equality involved only matched checks. The [failure partition](../reports/relative_drift_sources.csv) counts designs. A design can have multiple failed seams. It does not establish what a designer wanted for the unmapped seams.

The sign reversal repeats for Move, with a 13-design predicted advantage under complete coverage and a 29-design disadvantage under incomplete coverage. On the archived 10 mm projection the differences were +18 and −5. These are repeated measurements of the same images. Keep all failures and the original endpoint in the reserved comparison. Publish the coverage split alongside it. The full-cohort increase in T2 for equality cannot be interpreted as better recovery of target requests.

## Reproduction

Use the environment in [S245](height-study-replay.md) and run from the repository root. On a fresh private output directory, run the following in order. For an existing full receipt append `--published` to each `--full` command to compare all cases and public tables. Only the source audit reads the completed S253 grades.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_relative_drift.py tests/test_grade_relative_drift.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_relative_drift "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_relative_drift "$star" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_relative_drift "$star" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_relative_drift "$star" "$paired" "$refs" "$(sha256sum "$star/draw_relative_drift/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_relative_drift "$star" "$paired" "$refs" "$(sha256sum "$star/draw_relative_drift/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_relative_drift "$star" "$paired" "$refs" "$(sha256sum "$star/draw_relative_drift/all/done.json"|cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_relative_drift "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_relative_drift "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_relative_drift "$star" "$paired" "$refs" --full
```

Protocol `cd8e2ea5`, generation `fc154d8f`, grading `023351a2`, source audit `f9e2be92`. Full receipts begin with `0aad98400caffb03`, `4585b0414c6d980e` and `f6a9dcd8fbdccbd3`. Run `tests/test_relative_drift_reports.py` on the aggregate tables. No private cases or reference files are needed for that test.
