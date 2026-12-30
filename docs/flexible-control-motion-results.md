# S347. Both rotation policies recover the same three additional programs

[Protocol](flexible-control-motion.md) · [Full scores](../reports/control_motion_scores.csv) · [Trials](../reports/control_motion_trials.csv) · [Paired changes](../reports/control_motion_pairs.csv) · [Decision](../reports/control_motion_gate.csv)

We kept the [Joint layout, drawing and commands](boundary-to-geometry-results.md) of every development case. Each new solver used a five-step hard linearization to retry only unresolved drawings that survived an isolated seam screen. In [S252](height-curve-motion-results.md) the Height solver allowed penalized slack. Here each linearized step requires all seam inequalities. Similarity keeps every Bézier control at its original normalized location in the moving chord frame. Flexible optimizes interior controls independently. Both charge all vertex and control movements and bound each by 10 mm L1 relative to the raw drawing. Both guard against new cutting defects relative to both raw and archived output.

## All 500 attempts

| Command | Solver | Own rules | T2 | Verified | Joint | Cut failures | IoU | Stitch F1 | Chamfer mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aligned | Archive |145|115|87|82|75|.744822|.769722|16.576|
| Aligned | Similarity |165|121|90|85|75|.744933|.770554|16.572|
| Aligned | Flexible |164|120|90|85|75|.744864|.770054|16.576|
| Mode | Flexible |145|113|91|79|74|.744264|.766580|16.661|
| Equal | Flexible |133|105|74|38|78|.742685|.771966|17.343|

Under Aligned, Flexible gained three joint passes and lost none against Archive (+0.60 percentage points, 95% contour interval 0 to +1.62). It repaired 4,667 initially violated matched reference seams versus 4,632 and introduced 110 errors in both cases. On unfamiliar contours the joint count rose from one to two of 111, with one of 42 unfamiliar graphs passing in all three conditions. Against Similarity, Flexible did not change a single verified or joint outcome and lost one T2 pass. We retain Archive.

With the same Flexible policy, Aligned gained six joint passes and lost none against Mode (+1.20 points, +0.20 to +2.59). Verification alone gained five and lost six. This split matters because the joint endpoint requires correct commands in addition to geometric verification. The contrast gives no evidence of improved verification alone. These are repeated comparisons on a development split.

## The 27 failures in S345

Of 500 Aligned projections, 145 already met all issued rules and 263 had an isolated seam failing the necessary test. Of 92 trials Flexible accepted 19. A hard linearized step was infeasible for 55 and 18 exhausted the five iterations. These solver outcomes cannot establish that the nonlinear requests were impossible.

Among the [27 signed programs](simultaneous-transfer-results.md) that failed their own requests, 17 already had a complete geometric transfer and correct instructions. Four of these failed the isolated bound. Of the remaining 13 only three became joint successes. [S348](nonlinear-command-reach.md) checks the scope for further gains.

## Reproduction

Use the [S329 environment](boundary-to-geometry-results.md#reproduction) and the S345 grades. Run each production line without flags and then with `--published`, `--full`, and `--full --published`. Keep one CPU thread. The proposal pilot includes an additional eligible case.

```bash
python -m pytest -q -p no:cacheprovider tests/test_flexible_controls.py
python -m experiments.structure.draw_control_motion "$star"
python -m experiments.structure.grade_control_motion "$star" "$paired" "$refs" "$(sha256sum "$star/control_motion_draw/all/done.json"|cut -d' ' -f1)"
```

The code at 1071e123 yielded proposal receipt 1d1a692d. The independent grader at 9b0d413b produced 2411093a. Both full stages reproduced exactly.
