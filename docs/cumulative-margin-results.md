# Preserving seam requirements through conversion

[Protocol frozen before prediction](cumulative-margin.md) · [counts](../reports/cumulative_scores.csv) · [decisions](../reports/cumulative_decision.csv) · [failure transitions](../reports/cumroutes_changes.csv)

![Development comparison of seam retention](../paper/cumulative_margin.svg)

## What changed

On the same 484 image inputs outside the earlier [selected pilot](role-capacity-results.md#protecting-equality-seams-across-representations), **47 → 80** drawings met the joint requirement on the curves, the DXF sewing lines and the 25 mm rest mesh. Scaled gained 33 and lost none against Direct. Of those 33 gains, 18 previously failed only on DXF, ten only on the rest mesh and four on both. One additional drawing passed reassessment because its lost stitch matches went from three to zero. That drawing had all 19 reference seam residuals within tolerance in both versions. The T2 result was unchanged for every Program drawing.

The image-generated graph and Free contours are shared across the four sources of instructions in [the drawing experiment](role-drawing.md). Direct uses the existing projection with up to 30 mm L1 movement. Fixed targets 2.90 mm on the analytic lengths. Scaled estimates each edge's length change for both formats and uses a soft target of 2.98 mm on DXF and 2.99 mm on curves and mesh. The extra displacement per vertex cannot exceed 1 mm. We also constrain the full displacement relative to the original drawing, including curve support, then replay from the raw drawing. Only the predictions and their previews determine whether to apply the correction.

Independent verification requires the complete reference match, cutting and T2 checks, directed requirements and geometric reassessment. Joint success additionally requires the correct requests and compliance with the method's own instructions. Retention requires both conversions to pass structural checks and the same independent requests within 3 mm. Retained joint success additionally requires joint success on curves and compliance with the emitted instructions on both conversions. We grade unverified outputs as failures without converting them. [DXF readback](../scripts/verify_boundary_lengths.py) checks a closed sewing line per piece, point order and precision, compilation consistency and an external audit. Mesh lengths are measured along the triangulated rest boundary. Neither branch measures simulated fit.

## Main development contrast

| Program, 484 inputs | T2 | Verified | Joint | Retained verification | Retained joint | Mean IoU | Stitch F1 | Chamfer (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 145 | 90 | 79 | 56 | 47 | .728242 | .754700 | 16.971 |
| Fixed | 145 | 90 | 79 | 85 | 74 | .728240 | .755508 | 16.971 |
| Scaled | 145 | 91 | 80 | 91 | 80 | .728237 | .755078 | 16.971 |

Five Program rejections count as zero in both IoU and F1. Chamfer averages the 479 valid outputs. The paired retained-joint difference is +6.82 percentage points (95% interval +4.75 to +9.09 by design, +3.35 to +11.20 by 317 contour groups). Against Fixed the gain is six with no losses (+1.24 points, grouped interval +0.20 to +2.62). Both qualify under the frozen rule, which selects Scaled by count. These [paired intervals](../reports/cumulative_outside.csv) use 10,000 draws and seed 1212. There is no holdout claim or multiple-comparison adjustment. Earlier studies used these inputs.

## Does the learned reader account for the gain?

| Instructions with Scaled | T2 | Retained verification | Retained joint | IoU | F1 |
|---|---:|---:|---:|---:|---:|
| Program | 145 | 91 | 80 | .728237 | .755078 |
| Mode | 132 | 92 | 76 | .733718 | .756349 |
| Measured | 109 | 73 | 50 | .732892 | .758016 |
| Equal | 152 | 75 | 36 | .731858 | .756037 |

Program uses the learned reader supervised by program declarations. Mode uses the training mode of the selected bundle. Measured learns from the two training cut lengths. Equal requests length equality everywhere. All operate on the same upstream predictions. Program gains 31 and loses one joint pass versus Measured, and gains 44 with no losses versus Equal. But Mode itself goes from 46 to 76 retained joint passes under the same correction. Program gains only four against corrected Mode, with no losses and a grouped interval from zero to +1.84 points. Independent retention has five gains and six losses. Program's mean IoU is .005481 lower than Mode's. The conversion gains are shared. The evidence for the learned reader depends on which control and outcome we choose.

## All 500, prior 16 and unseen graphs

On [all 500](../reports/cumulative_all.csv), Program's retained joint counts are 50, 81 and 90 in Direct, Fixed and Scaled order. Its corresponding independent counts are 59, 92 and 101. Both corrected Program and corrected Mode retain 101 independent successes, with six paired wins each. Joint counts favor Program 90 to 84 (grouped interval +0.22 to +2.33 points) on this larger set that includes examples selected for correct Program instructions. All 42 designs with training-unseen graphs still fail independent verification across methods. They already lack a complete pre-projection match. No change to a length target can supply that missing correspondence.

For the prior 16, retained joint counts are 3, 7 and 10. The earlier Scaled test without cumulative curve limits in the LP retained eight. The current Scaled policy still drops mean F1 there from 1 to .988281. Across all 500 Program cases it raises F1 on seven and lowers it on four. Mean IoU changes from .730941 to .730937. Small mean changes do not ensure that each geometry is preserved.

The [gate counts](../reports/cumulative_gate.csv) show 165 Scaled and 147 Fixed acceptances for Program. Both retain five rejections, 169 analytically unsatisfied predictions and 157 already passing predictions. Six attempted corrections across instructions and policies fail reconstruction on two inputs because an edge would invert. These are counted under budget checks and revert to Direct. No verified Program drawings triggered conversion exceptions.

**Decision.** Retain Scaled as a development step for matched drawings. Keep Direct as the unchanged control. Prioritize the missing correspondence on new structures, separating whether the required boundary and mate candidates exist from whether they receive adequate image scores. Preserve the reserved E1 specification.

## Reproduction

Use the private paths and CPU setup from [the shared motion comparison](role-capacity-results.md#reproduction), after the prior motion grades and transfer subset exist. The prediction pilot uses ranks 1–8 and 113–120. These engineering checks are distinct from the 16 designs chosen by the prior feasibility study.

```bash
twice scripts/predict_motion_limits.py "$star"
twice scripts/grade_motion_limits.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/summarize_motion_limits.py "$star"
"${cpu[@]}" scripts/trace_motion_limits.py "$star"
```

On the completed study, the following commands regenerate every blind correction, verify the grade records and recompute the 16 engineering pilot scores, check the public tables against the private archive and rebuild the figure. Regenerating every correction takes time on CPU. The checks during this study replayed the prediction pilot during generation, then independently replayed the grading pilot and verified all input digests.

```bash
"${cpu[@]}" scripts/predict_motion_limits.py "$star" --replay
"${cpu[@]}" scripts/grade_motion_limits.py "$star" "$paired" "$refs" --verify
"${cpu[@]}" scripts/summarize_motion_limits.py "$star" --published
"${cpu[@]}" scripts/trace_motion_limits.py "$star" --published
"${cpu[@]}" scripts/plot_cumulative_margin.py
git diff --exit-code -- paper/cumulative_margin.svg
```

Full manifest SHA-256 prefixes are `4db4025c`, `040e8392`, `5d9c4a85` and `5c026b5b` in prediction, evaluation, summary and failure-transition order. Individual predictions, traces and reference data stay on the server.
