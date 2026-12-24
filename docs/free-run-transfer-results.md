# Predicted subdivision added one complete match and no verified designs

[Protocol](free-run-transfer.md) · [Outcomes](../reports/free_run_transfer.csv) · [Prediction stages](../reports/free_run_stages.csv) · [Paired changes](../reports/free_run_changes.csv)

With the original geometric matcher, the [two-sided evaluation gain](vector-intervals-results.md) did not carry over to generation. The primary method asks a second image generator for free-edge counts and normalized lengths. The [refit](../experiments/structure/free_run_fit.py) preserves Vector's sewn curves, addresses after reindexing, partners and commands. No reference information is available for the [prediction](../experiments/structure/predict_free_run_transfer.py). Every changed drawing is [regraded](../experiments/structure/grade_free_run_transfer.py) at both the original and projected coordinates.

| Source | Designs proposing changes | Designs changed | Gaps requested | Gaps accepted | Complete | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Vector | 0 | 0 | 0 | 0 | 184 | .769419 |
| Geometry | 48 | 16 | 96 | 25 | 185 | .769794 |
| Geometry counts with uniform spacing | 48 | 17 | 96 | 27 | 185 | .769794 |
| Program | 38 | 16 | 79 | 23 | 185 | .769794 |
| Geometry from the next image | 0 | 0 | 0 | 0 | 184 | .769419 |

All conditions had 181 T2 passes, 115 verified and 91 joint successes, 111 and 87 with direction enforced, 80 cut failures and .740994 mean IoU. The Geometry and uniform rules agreed on every reported per-design score. No case in the 111 unfamiliar contours received a proposal. The shifted control lacked compatible signed orders, so its abstention cannot isolate the benefit of the image-dependent knot fractions.

For Geometry, 26 direct generations failed, 280 disagreed on signed order, 36 could not align under the geometric panel assignment, three disagreed on free interval presence and 107 already agreed on counts. The other 48 requested 96 changes. Of these, 69 failed the fit guard and two were withheld for cutting. Among ten key edge-coverage failures, seven had proposals. Eleven of twelve proposed changes were stopped by the guard. The only accepted edit recovered no additional seam. This motivates [checking the failed fits](free-run-guard.md) before attributing the problem to the representation. The continuation criterion failed.

Run `experiments/structure/predict_free_run_transfer.py ROOT VALIDATION` and `experiments/structure/grade_free_run_transfer.py ROOT PAIRED REFS` with the [S116 private paths](generator-fallback-results.md) and the S118 archives in place. Use `--published` for replay. Cubic control points and the identity of the affected intervals stay on the research server.
