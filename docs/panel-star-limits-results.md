# Local connections alone admit many assignments that the predicted instructions forbid

[Protocol](panel-star-limits.md) · [Solver](../scripts/audit_panel_star_limits.py) · [All bounds](../reports/panelbound_scores.csv) · [Actual assignments](panel-stars-results.md)

The 111 unfamiliar designs supplied 3,852 evaluations of target panels with an ease or gather across three runs of Original. Of these, 663 matched all joins initially. At most 3,117 panels could match if we completely ignored positions, boundary order and orientations. The constraints on incident structure alone exclude at least 735 panels, accounting for 23.0% of the 3,189 initial misses. **After requiring the predicted operations, directions and numerical values, at most 303 panels could match.** This is only 7.9% of the target evaluations even before drawing or cutting checks.

| Original, panels with ease or gather | Targets | Count bound | Structural bound | Command bound | Initial geometric matches | Stable and correct requests | Passed all local checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 500 | 10,824 | 9,437 | 9,301 | 1,379 | 3,471 | 781 | 622 |
| Unseen 111 | 3,852 | 3,184 | 3,117 | 303 | 663 | 89 | 55 |
| Novel 42 | 1,791 | 1,497 | 1,453 | 105 | 225 | 12 | 7 |

Each bound maximizes a separate assignment. Initial geometric matches do not require correct commands. A generated panel can serve as the center only once, but an assignment of its neighbors can disagree with the choice made at a different center. Thus even 303 may be impossible. The excess of the structural bound over the initial geometric matches does not establish a recoverable gain.

On the same drawings in the 111, Mode admitted at most 254 and Interval 279 under the full command test. In actual local execution Mode passed 63 and Interval 61, both above Original's 55. A larger opportunity under free assignment therefore supplies no empirical advantage. The [next diagnostic](panel-role-limits.md) separates the costs of operation type, donor and numerical value.

Reuse the [corrected panel checks](panel-stars-results.md#verification-and-replay) and run `twice scripts/audit_panel_star_limits.py "$star" "$paired" "$refs"`, or replay with `--published`. Receipts begin 3895ad18 and 7c6cd524.
