# Counting sewing direction changes the conclusion on unfamiliar drawings

[Protocol](vector-intervals.md) · [Counts](../reports/vector_intervals.csv) · [Transitions](../reports/vector_interval_pairs.csv) · [Code](../experiments/structure/audit_vector_intervals.py)

We reconstructed the Vector drawings before and after the original projection. All 500 initial completeness, verification and joint flags reproduced. A signed assignment additionally preserves panel membership, the next sewn edge around every panel, the partner and the flip. Signed verification requires this on the actual geometric maps before and after projection.

| Evaluator | Complete | Signed at entry | Verified | Signed verified | Joint | Signed joint |
|---|---:|---:|---:|---:|---:|---:|
| Original | 184 | 176 | 115 | 111 | 91 | 87 |
| Whole free intervals | 210 | 201 | 129 | 125 | 101 | 97 |
| Whole intervals, twice the sampling density | 210 | 201 | 129 | 125 | 101 | 97 |

Among the 111 training-unseen signed contours, four of the seven original Joint successes failed the additional check. Three survived. These four account for the entire Joint reduction. None of the 42 training-unseen panel multigraphs matched completely under either convention. These are overlapping subgroups of the same 500 inputs.

Merging adjacent unsewn edges on both sides of assignment changed 30 initial endpoint maps. It recovered 26 complete maps, 14 signed verifications and ten signed joint successes without losses. Nine of the ten [S117 edge coverage failures](vector-correspondence-results.md) gained signed verification and eight gained signed joint success. Doubling sampling density changed no initial endpoint map or recorded pass flag. This checks one refinement only.

Both-side merging uses the target's sewn-edge mask during grading. No generated drawing changed. The results meet the condition for a [prediction experiment](free-run-transfer.md) evaluated under the original assignment. The 125 count is specific to this evaluation sensitivity analysis.

Run `experiments/structure/audit_vector_intervals.py ROOT PAIRED REFS` with the S117 paths. Append `--published` to check the archived cases. The initial and final correspondence records stay private. The post_signed column counts initial signed matches that also have a signed map after solving. The stronger verification endpoint further checks stable addresses and residuals.
