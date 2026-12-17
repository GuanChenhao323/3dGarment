# Do correct instructions change every-edit accuracy?

We joined the sealed instruction and edit records by their original hashes. This [retrospective audit](design-edit-audit.md) uses identical drawings, seam addresses, proposed changes and reference decisions. A design passes behavior when its screen answers every proposed edit correctly. Joint requires verified original geometry, recovery of all reference instructions and compliance with the predicted program before editing. The two tests can disagree.

Of 500 inputs, 115 provided verified parents. Of these, 90 had at least one permitted change. The other 25 could pass behavior by rejecting every proposal. Across 2,432 changes, 555 were permitted. We include the other 385 inputs as failures in the 500-input yield.

| Screen | Every decision correct / 500 | Correct on active parents / 90 | Joint / 500 | Both / 500 | Parents with false approvals | Parents with missed approvals |
|---|---:|---:|---:|---:|---:|---:|
| Separate | 96 | 71 | 60 | 60 | 0 | 19 |
| Ease count | 96 | 71 | 64 | 64 | 0 | 19 |
| Histogram | 96 | 71 | 65 | 64 | 0 | 19 |
| Measured | 97 | 73 | 55 | 55 | 3 | 15 |
| Categorical | 100 | 75 | 91 | 88 | 0 | 15 |
| Interval | 100 | 75 | 91 | 88 | 0 | 15 |
| Interval point decision | 98 | 73 | 91 | 91 | 13 | 8 |

Except for Separate and the last row, each screen uses the [fixed 0.05 allowance support rule](edit-permission.md). Joint evaluates the underlying point instructions on the original drawing. The last two rows share these instructions. The conservative screen misses at least one permitted edit on three parents with complete instructions. The point decision passes those parents but also makes false approvals elsewhere.

## Transition from the matched control

Interval gained 30 and lost three original joint passes against Ease count. Of the 30 gains, the two screens already agreed with the reference on every edit for 23 parents. Three still had errors under both screens. Only four changed from an imperfect set of decisions to a perfect set. All three joint losses retained perfect edit behavior. Of the 21 parents where neither approach recovered the complete program, nine still passed behavior with both screens. Finite edit agreement cannot identify the original instructions uniquely.

The four gains with no losses correspond to +0.80 percentage points on all 500 (95% paired interval +0.20 to +1.60, graph interval +0.18 to +1.69). Among 115 verified parents the difference was +3.48 points (graph interval +0.75 to +7.95). Only four reference graphs had nonzero changes. The exact two-sided sign test gives p = .125, so the decision rule fails against both Ease count and Separate. There was no advantage over Categorical. Keep the instruction and edit claims separate and stop expanding this development screen.

[Design counts](../reports/design_edit_scores.csv) · [Paired contrasts](../reports/design_edit_pairs.csv) · [Joint transitions](../reports/design_edit_transitions.csv)

## Reproduction

After the [permission study](edit-permission-results.md), use the same private root. The final command reconstructs the rows from their three upstream sources, checks the full study records and compares every aggregate against the published files.

```bash
audit=(nice -n19 "$py" -B scripts/design_edit.py "$root")
"${audit[@]}" --first
"${audit[@]}"
"${audit[@]}" --published
```
