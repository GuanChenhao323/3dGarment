# S346. Can a panel tie explain the lost witnesses?

Use only the [S345](simultaneous-transfer.md) opportunity set, defined per policy as a simultaneous signed and cut pass with no original joint pass. Keep the same raw panels, final coordinates, commands, reference and sewn cycles. Compare the five original policies. Aligned remains primary. Do not query E1.

Compute the original centroid-aligned Chamfer matrix sampled at 2 mm before and after projection. Treat its stored binary floating-point entries as exact numbers. With a common power-of-two denominator, solve the two square assignments with integer costs. Verify dual feasibility and equality of primal and dual costs. For each matrix, a perfect assignment is optimal exactly when every chosen edge has zero slack. This condition applies to entire assignments. Individual tight edges need not occur in any optimum. Check whether the production panel assignment attains the same integer optimum.

Independently reconstruct the S345 compatible sewn maps using component enumeration. Find one simultaneous command and residual witness subject to each cumulative restriction.

1. Its initial panel assignment has zero excess over the exact minimum.
2. The same panel assignment is optimal on final geometry.
3. Each mapped seam endpoint also agrees with the production within-panel edge assignments before and after projection.

For each rejected initial optimum also report the minimum additional initial summed panel cost of a compatible witness. Separate changes below or equal to 1e-8 mm for comparison with earlier numerically tolerant audits. None of these witnesses enters generation or changes the main scores. Do not infer a deployable selector from a target-assisted test. Run the initial eight and an eligible pilot before expanding.

If at least five Aligned misses admit step 3, test tie handling using structure without consulting operation labels. Otherwise prioritize motion constraints on the 27 failures of the issued requests. A motion intervention must retain the original displacement budget, command list and independent geometry checks.
