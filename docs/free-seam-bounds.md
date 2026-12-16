# Which generated drawings can the endpoint solver repair?

We return to the 500 [paired development images](paired8-results.md). Both adapters generated their own panels and stitch addresses. We keep each adapter's original geometric matching. This is a **privileged diagnosis** on the complete subset. A complete drawing matches every stitch in both directions. We substitute the independent construction declarations at all matched addresses. The 500-image analysis overlaps the 388-image development ablation. Counts across adapters describe outputs and may include the same image twice.

## What the budget rules out

| Model | Inputs | Rejected | Complete | Raw miss | Single-step miss | Excluded by bound | Recovered in six steps or fewer | Unresolved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry | 500 | 26 | 141 | 82 | 39 | 37 | 2 | 0 |
| Program | 500 | 32 | 126 | 68 | 33 | 32 | 0 | 1 |

A miss means at least one directed residual exceeds 3 mm on the original correspondence. These counts do not include failures of cutting geometry, T2 or subsequent rematching as separate criteria. The [one-step counts](../reports/paired8_failures.csv) agree with the earlier declaration exchange. The last three columns partition these misses. No design satisfying all directed requests in one step lost that status under iterative refinement. [Machine-readable counts](../reports/free_bound_scores.csv).

The [length bound](activate-ease.md#bound-and-scope) relaxes shared endpoints. A single excluded pair suffices to rule out simultaneous satisfaction. Across the two runs, the 154 excluded pairs contain 111 gather, 19 ease and 24 equal-length requests. These are counts among excluded pairs. They do not estimate the risk of exclusion given a particular relation type.

The solver fixes circular arcs and interior controls and allows 10 mm L1 travel per vertex. A certificate says nothing about changing a pairing, editing a control point, reallocating boundary edges, or drawing a different pattern. Matching itself can be ambiguous. We make no global claim about a source design's manufacturability.

## Reproduction

Use the archived image prediction, validation declaration and address-table directories described in [the development study](draft-edge-transfer.md). The head directory is a private study output under the user's home. Run in the research checkout with the project and scripts on PYTHONPATH. No shared images are read by these diagnostics.

```bash
twice() {
  python -B "$@" --first && python -B "$@"
}
twice scripts/bound_free_seams.py "$validation" "$refs" "$lookup" "$head"
cmp "$head/seam_bounds/all/scores.csv" reports/free_bound_scores.csv
```

## Source check and model warnings

For each excluded pair we checked the same declared request on the original reference vertices. Eight of 82 Geometry pairs and eight of 72 Program pairs also failed there. Even restricting to complete outputs where **every** reference request passed at 3 mm leaves 27 of 114 Geometry drawings and 26 of 101 Program drawings excluded. At least one excluded pair has a passing source in 35 and 30 outputs respectively. Some source seams are inconsistent, so the full counts cannot all be attributed to generation error.

We ran the same bound on the model's requested relations without reading the independent declarations. The [warning table](../reports/free_alert_scores.csv) compares alerts to reference-based exclusions on complete drawings. The comparator uses an outer bound. An output without a certificate might still fail.

| Drawing and requests | Complete | Reference exclusion | Model alert | Both | Same offending seam | Flagged excluded pairs |
|---|---:|---:|---:|---:|---:|---:|
| Geometry, Procedure | 141 | 37 | 27 | 24 | 21 | 49 / 82 |
| Program, Procedure | 126 | 32 | 26 | 21 | 20 | 45 / 72 |
| Program, Emitted | 126 | 32 | 25 | 22 | 19 | 48 / 72 |

Only 16 of the 72 excluded Program pairs had an emitted instruction that passed the independent type, donor and amount test. A warning can locate an inconsistent edge while proposing the wrong remedy. The complete subset itself requires references to identify. A usable selector must run on every input and preserve failures.

```bash
twice scripts/check_bound_signals.py "$validation" "$refs" "$draw" "$lookup" "$head"
cmp "$head/bound_alerts/all/scores.csv" reports/free_alert_scores.csv
```
