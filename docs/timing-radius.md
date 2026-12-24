# Can a larger correction radius recover the construction gains?

[S146](closure-timing-results.md) found 57 additional fixed-map passes under Full versus Late. All 57 final drawings exceed the original 10 mm radius. Test how much of this difference can be achieved by enlarging the original late solver's radius alone. This diagnostic never changes an image-only prediction or an independent grade.

## Matched vertex envelope

Use all 177 eligible plans and retain the full 500-rank ledger. For each design measure the largest L1 difference between corresponding vertices in the original predicted closure and the final Full drawing. Let R be the larger of this value and 10 mm. Both final results must lie within this same vertex envelope centered on the predicted closure. R depends on a privileged solution. It does not bound the intermediate path, the curve interiors in Full or the motion of the panel centroid separately. The original late solver also limits curve supports and retains stitched chord directions. A deficit cannot uniquely identify timing as the cause.

Replay Late at 10 mm and require the stored solution step and checks to agree. Reuse this result when R is 10 mm. Otherwise run the same solver once with R, using the original order, interior targets, step selection, degeneracy, cut and seam guards. No best-of or post-selection. Compare Wide to Late and Full on length passes and the conjunction with cutting, failing stitches, cut failures, total displacement and fixed-panel fidelity. Report paired gains and losses and all solver failures. Retain the 59 geometric misses and report the 57 additional Full passes separately.

For Wide failures among the 57, solve the hard minimum-radius linear model with the same edge restrictions and 3 mm tolerance. Replay the witness, check the residuals and motion to 0.00001 mm, and distinguish infeasible, exceeding R, feasible with a cut failure and feasible with clean cuts. A numerical failure is unresolved. A cut failure of one minimum-radius solution does not imply cuts are impossible.

If Wide recovers at least 29 of the 57 combined passes, use a larger-radius late control wherever early construction is compared in the paper. If it misses a majority, use the minimum-radius replay to distinguish a restricted drawing family from a practical solver failure. In either case retain the original 10 mm autonomous comparisons.
