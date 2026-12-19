# Reserve space for numerical error at execution

The [trace](request-transfer-audit.md) found a transfer failure on four of the six newly correct programs when weighting by lengths under emitted roles. These drawings satisfied the model's own requests. Test whether this is avoidable without changing the generated programs. Use the same 500 development drawings and the same archived 8B answers. The earlier [ease refinement](paired-amounts.md) addressed a cap close to the boundary. Here the uncertainty set comes from the error allowed by the numerical test.

## Derivation

Let p denote the predicted donor multiplier and t the true one. Use one plus the cap for ease. With true reference receiver length R, numerical recovery permits R |p/t − 1| ≤ 3. If the current lengths are D and B, the independent signed residual satisfies

    D/t − B = (D/p − B) + (D/p)(p/t − 1).

A pass of the instruction and a pass of the projected geometry against its own program can consume the tolerance twice. For instance, on a reference receiver of 100 mm, a prediction 1.20 for a true gather of 1.18 has numerical error 1.695 mm. For D = 122 mm and B = 100 mm the solver residual is 1.667 mm but the independent residual is 3.390 mm.

Take the initial projected receiver length B0 as a proxy for R. Hold the proxy fixed during correction. For gathers t ≥ 1.1. For ease t ≥ 1. Thus the plausible reciprocal multiplier has upper bound min(1/floor, (1 + 3/B0)/p). Use lower bound max(0, (1 − 3/B0)/p) for gathers. The lower ease inequality is always B − D ≤ 3. This gives two affine inequalities in D and B for worst case residual at most 3 mm. With correct roles this protects against the entire numerical acceptance set if B0 ≤ R and the inequalities actually hold. The proxy may exceed R and some inequalities may remain unsatisfied. There is no guarantee for arbitrary predictions, T2 or rematching.

## Test

Original keeps the stored projection. Tight targets 0.99 mm for both nominal inequalities of every directed operation. Reserve uses the same nominal conditions plus the two worst-case inequalities, targeting 3 mm. Equality keeps the 3 mm tolerance. Use one nonnegative maximum-excess variable per seam, summed with 0.02 times incremental L1 motion. Protect every nominal pass in both modes. Correct only fully self-compliant predictions. Incomplete or rejected generations remain in the denominator. Do not use any reference, correspondence or initial grading flags to trigger a correction. Only activate endpoints on directed operations with positive excess. Freeze circular arc endpoints and keep the cumulative L1 displacement of each vertex from the unprojected drawing at most 10 mm. Try a single linearized step with scales 1, 1/2, 1/4 and 1/8 in order. Accept the first strict reduction of exact total excess with no newly failed nominal seam, degenerate edge or additional local cutting failure. Keep the previous projection if no scale qualifies.

Apply all three variants to the Procedure and Emitted instructions and their two Contour replacements. Reuse equal projections only for identical instructions and vertices on the same drawing. First eight ranks then all 500. Seal the projections before independent scoring. Preserve the stored original grade for exact copies. Check reference assignment, cutting, T2, verification, joint success, geometry and altered designs including newly introduced errors on changed results. Reconcile all original joint counts.

Primary contrast is Reserve versus Tight for joint success under Emitted roles with Contour amounts. Require two net additional successes, a gain over Original for this program, no increase in cutting failures and at most .001 loss in each of mean IoU and F1 versus Original. For any broader claim report all four instruction sources and the unchanged original Emitted model. This is a single development test motivated by observed failures. It cannot replace the held-out protocol. If Tight ties or wins, do not promote the uncertainty inequalities on this evidence.
