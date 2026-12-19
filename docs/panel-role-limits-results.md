# The first failure at a stable panel is usually the operation type or amount

[Protocol](panel-role-limits.md) · [Implementation](../scripts/audit_panel_role_limits.py) · [Counts](../reports/panelrole_scores.csv)

The primary cohort is the 111 training-unseen contours. The [original reader](panel-stars-results.md) had 521 stable target panel matches involving ease or gathering across the three fits. Of these 521, **218 failed on type, 26 more on donor and 188 more on amount**. The remaining 89 had correct instructions. These are nested tests. A panel with one wrong type may also have a wrong amount elsewhere. It contributes only to the first failure.

| Comparison | Structure | Type | Also donor | Also amount |
|---|---:|---:|---:|---:|
| Original, relaxed | 3,117 | 1,937 | 1,736 | 303 |
| Original, stable | 521 | 303 | 277 | 89 |
| Mode, stable | 529 | 289 | 270 | 88 |
| Interval, stable | 536 | 316 | 302 | 99 |
| Marginal with mode, stable | 527 | 274 | 259 | 80 |

The relaxed bounds permit different assignments at each stage. The cost of testing the amount was 1,433 of 2,814 lost panels (50.9%). Under the actual correspondence it was 188 of 432 (43.5%). The numerical screen required at least half on both measures. We therefore examine [type mistakes on the actual joins](panel-kind-errors.md) before more work on numerical calibration.

For the relaxed check we maximize the minimum agreement over permutations of parallel edges and then over assignments of neighbors. A separate matching of centers at each threshold recovers the earlier structural and full-instruction maxima. For the observed centers we inspect every incident operation directly, including the original donor of a loop. The complete request sets must agree with the stored lists of panel identifiers.

Reuse the [panel bound inputs](panel-star-limits-results.md). Run `twice scripts/audit_panel_role_limits.py "$star" "$paired" "$refs"` or one full invocation with `--published`. Receipts begin 5debe633 and f64fb9fd.
