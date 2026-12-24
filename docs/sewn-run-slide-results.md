# Moving sewn edges together preserves length but explains little position error

[Plan](sewn-run-slide.md) · [Edits](../reports/sewn_slide_scores.csv) · [Bounds](../reports/sewn_slide_limits.csv) · [Decision](../reports/sewn_slide_gate.csv)

We supplied target displacements at fixed addresses on the 109 diagnostic Joint successes among 500 development images. Ninety-nine designs admitted motion on 880 eligible runs. Every proposed edit preserved all sewn lengths, model requests, independent residuals and cutting checks at those addresses. This separate 10 mm L1 budget started from the solved coordinates. No new verification or generation score follows from this edit.

| Intervention | Better / worse | Improved by at least 1 mm | Median RMS reduction | Pooled squared error removed | With original centroid held fixed |
|---|---:|---:|---:|---:|---:|
| Along the run span |82 / 13|36|0.489 mm|2.31%|4.91%|
| Free 2D translation |85 / 9|53|0.973 mm|3.38%|9.02%|

Recomputing the outline centroid absorbs much of the apparent gain. In the second condition, 45 of 87 original successes improved by at least 1 mm, but only three of the twelve additional ones did. Neither condition reached the 10% pooled target. We stop the planned local displacement predictor and [check the role of panel coordinates](intrinsic-seam-spacing.md).

There is also a limit on the entire class of rigid translations of sewn runs. Within each run, subtract the mean endpoint error. These differences cannot change with a common translation, even after recentering the panel. Their pooled squared norm alone leaves at most 35.05% removable. On a panel with N endpoint observations, center the repeated run means across the panel and let D be their joint Euclidean norm. A stack of allowed displacements has norm at most 10√N and centering cannot increase its norm. Even allowing arbitrary centroid displacement, at least max(0, D − 10√N)² remains in addition to the within-run sum. The resulting optimistic upper bound on removable error is 30.73%. The two tested edits need not attain that bound.

Run `python -B -m experiments.structure.sewn_run_slide ROOT PAIRED REFS` after [S202](vector-location-scale-results.md). Add `--published` for replay. Revision 58532b65, first eight `bcdbb5066340f5087365f0ddb43f5220f6a7c0e467a4dc930055f6e7aeafbda5`, all `4aabf05074b05f8ed1bd22592a63fe8ea3d12c837a9999c1821f4e7f1fedc35e`.
