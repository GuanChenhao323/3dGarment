# What did the extra displacement buy?

[Size protocol](panel-scale-plan.md) · [Counts](../reports/pdsize_counts.csv) · [Distinct designs](../reports/pdsize_unique.csv) · [Direct control protocol](panel-scale-controls.md) · [Direct counts](../reports/pdctrl_counts.csv) · [Overlap](../reports/pdctrl_unique.csv) · [Command errors](../reports/pdctrl_errors.csv)

**Do not promote panel sizing.** Planning for the next projection beat a size fit that only reduced the current seam violations. A single projection with the same overall upper bound recovered the same plain design and one more design. Both fits made the same joint successes, so each row below counts each input once. None of the 42 unfamiliar panel multigraphs reached an initial complete match. These development results leave the 10 mm study and the reserved test unchanged.

| Execution | Verified /111 | Joint /111 | Joint on designs requiring ease or gathering |
|---|---:|---:|---:|
| Original sizes, predicted commands, 10 mm | 0 | 0 | 0 |
| Immediate, predicted, 10 + 10 mm | 0 | 0 | 0 |
| Lookahead, predicted, 10 + 10 mm | 1 | 1 | 0 |
| Direct, equal, 20 mm | 2 | 1 | 0 |
| Direct, training mode, 20 mm | 2 | 2 | 1 |
| Direct, predicted, 20 mm | 2 | 2 | 1 |
| Direct, privileged declarations, 20 mm | 4 | 4 | 3 |

Verified requires a complete initial match, no directed error beyond tolerance, cutting validity, stable correspondence on rematching and independent T2. Joint additionally requires correct instructions and compliance with the emitted program. Equality verified the same two designs as prediction, although it described only the plain design correctly. On both hits predicted instructions were identical to the training modes. All these controls operate on drawings already conditioned on predicted instructions. They compare execution on a fixed drawing and cannot measure the benefit of learning the generator itself.

## How size selection changed the feasible set

For panel i with center c at its vertex mean, replace each point x by c + (1 + t)(x − c). The curve controls transform with the vertices. A later local adjustment d to an edge gives final length (1 + t)L + d. Uniform scaling preserves the chord direction and the ratio of curve support to length, so the local endpoint and motion constraints remain linear. We bound |t| by .1 and |t| times the maximum L1 distance from c by 10 mm, using conservative control hulls for Béziers. We prevent newly short edges. The minimum-sum plan anticipates a second adjustment of up to 9.99 mm and leaves .01 mm of additional tolerance. Only the scale survives. We independently decode the new drawing and rerun Reserve. Immediate receives the same eligible drawings, per-panel caps and total movement allowance but minimizes the sum of initial excess errors. Both use the unmodified baseline elsewhere.

For fits 1214 and 1215, 6 and 7 drawings were initially feasible under Reserve using the predicted commands alone. Of the rest, 6 and 8 admitted a size plan. All 14 proposals in each method passed the scaling checks. Immediate reached 7 and 8 feasible drawings in total, Lookahead reached 12 and 15. The other 195 outputs had no solution in the guarded planner. Feasibility here ignores the reference. No initial complete matches were gained or lost, leaving 5 and 7, three with correct instructions in each fit. Mean initial IoU and F1 changed by less than .001 per fit for Lookahead. The recovered design, outside the motivating example, used 34 equalities. Its two different drawings moved by at most 1.471 and 9.332 mm during sizing and 9.987 mm at the vertices during each final projection. The staged screen thus passed its initial development gate.

## Why a simpler control changes the decision

We subsequently gave Reserve 20 mm directly from the original coordinates. Each original 10 mm solution and score was reproduced on the 12 complete starts. The direct arm uses the original correspondence, counts repaired and damaged seams against that mapping, and rematches the result independently. We check the whole displacement from the original, including the solver's curve bounds. The maximum allowed movement is comparable across arms. The admissible deformations and realized movements differ.

The two extra designs recovered only by the privileged diagnostic contain 67 stitches together. In both fits all 55 equalities were recognized. In 1214 the predicted type was wrong for five of six ease seams and one of six gathers. One ease amount and three gather amounts also failed the 3 mm reference test. In 1215 all six ease types were wrong and five gather amounts missed tolerance. No additional donor error occurred among correct types. No amount-only correction can restore these programs. The four remaining complete drawings across three designs exceeded 20 mm even with declarations. Among 111 inputs, 104 never reached a complete initial match in either fit.

This evidence favors measuring whether new image features improve both operation type and amount on a common set of generated addresses before expanding the geometry solver. The small number of correct graphs makes joint success alone a poor development signal. A new selector needs a paired improvement over the training mode on independent commands, followed by stable verification at the original budget.

## Reproduction

Use the [repeat inputs](assignment-repeat-results.md#replay). Run the first eight before the full pass for each of the first three scripts. All private IDs and per-case receipts stay in the study directory. The scripts check the frozen files before reuse. The final audit uses only the sealed results. Add `--published` to the two graders and the audit to compare aggregate bytes to this commit.

```bash
for phase in --first ""; do
    python -B scripts/plan_panel_scales.py "$star" $phase
done
for script in grade_panel_scales direct_motion_control; do
    for phase in --first ""; do
        python -B "scripts/$script.py" "$star" "$paired" "$refs" $phase
    done
done
python -B scripts/audit_direct_rules.py "$star" "$paired" "$refs"
```

The size tables sum initial IoU and F1 in parts per million over the entire cohort. Post-projection sums apply only to complete starts. Direct table strata use those complete starts, with blank feasibility entries for methods outside the direct comparison. The distinct-design tables take a union across fits, never a sum. Program error columns apply tests in order of type, donor and amount. The subset labels in the error table refer to joint success under predicted versus declared commands.
