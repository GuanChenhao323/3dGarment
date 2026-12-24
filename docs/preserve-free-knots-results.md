# Keeping corners recovered five verifications and lost one

[Protocol](preserve-free-knots.md) · [Outcomes](../reports/free_knots.csv) · [Edits](../reports/free_knot_stages.csv) · [Transitions](../reports/free_knot_changes.csv) · [Subdivision](../experiments/structure/preserve_free_knots.py)

On the 500 development images we reused the 96 proposed free-interval count changes from [Geometry](free-run-transfer-results.md). We declined all 42 requests for fewer pieces. For increases we retained every original vertex, matched existing breaks to proposed ones in arc-length order and inserted the remaining breaks by exact Bézier subdivision. The initial continuous curves stay the same. Solved endpoints retain their original motion, with added control points and internal vertices fixed. We checked the solved path separately. The original sewn curves, stitches and commands stayed fixed throughout.

| Method | Complete | Verified | Joint | Signed verified | Signed joint | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Vector | 184 | 115 | 91 | 111 | 87 | .769419 |
| S119 refit | 185 | 115 | 91 | 111 | 87 | .769794 |
| Uniform proposed fractions | 188 | 117 | 92 | 113 | 88 | .770294 |
| Bisect longest piece | 189 | 118 | 92 | 114 | 88 | .770419 |
| Geometry fractions | 190 | 119 | 93 | 115 | 89 | .770544 |

The last three methods use identical requested counts. Geometry fractions passed the sampled deviation check on all 54 increases. The cut guard held back two edits. We added 89 vertices over 52 intervals in 30 drawings. The maximum sampled path change rounded to 0.002 mm. There were no changes in the 181 T2 passes or the 80 failures of the cutting check. Per-design IoU rounded to parts per million stayed fixed. Eight pairing scores rose and one fell.

The original and signed verification counts both rose by four. The five gains were among the 14 [reference-assisted interval recoveries](vector-intervals-results.md). Four came from the ten edge-coverage failures. A previously verified drawing was lost elsewhere. Signed joint gained three and lost one. Geometry's fractions gained two signed verifications over uniform and one over longest. None of the 111 unfamiliar contours received a change, including all 42 new panel multigraphs.

**Decision.** The prespecified minimum was five net signed verifications. Four is below it. Keep Vector as the default. The improvement in the original score reflects sensitivity to the representation of free edges. The same sewn curves and T2 outcomes provide no evidence of improved seam execution. The changes are too few and the development inputs too familiar to claim generalization.

Run `experiments/structure/predict_free_knots.py ROOT` and `experiments/structure/grade_free_knots.py ROOT PAIRED REFS` with the same paths as S119. Add `--published` for replay. In the tables, gain denotes the original 14 additional signed verifications obtained by changing the evaluator. No such flag enters prediction.
