# Preserve initially feasible requests under both interpretations

The [matched transitions](exchange-harms-results.md) show a gap in the connected selector. Minimum can honor an incorrect primary while discarding an initially satisfied auxiliary request. S191 compares two output-only safeguards, using both orders of the same inputs as S189. This is an exploratory development comparison with no changes to E1.

## Intervention

Begin with each reader's sealed connected outcome and its raw Program drawing. Keep it when the primary is fully satisfied on that outcome or when no auxiliary request changes from passing on raw to failing on that outcome. Otherwise protect every request under either reader with raw directed residual at most 3 mm. Keep all original commands and addresses. Each changed vertex may use its raw or connected position. The all-raw choice is feasible. Enforce the same 10 mm per-vertex limit.

* **Group** restores all changed vertices connected through incident stitches to a violated protected request, transitively. Include unmatched and self stitches.
* **Least** minimizes total Euclidean travel back from the connected output to raw while protecting those requests. Enumerate endpoint bits on each protected request and exclude violating configurations using the same binary solver as Minimum. Solve with zero relative gap and recheck every nonlinear constraint.

For both candidates, restore raw if the proposed drawing fails structure, short-edge or cutting checks. Record vetoes. Confirm that no protected request fails on a triggered drawing. Keep generation failures in the denominator. Run the eight-case prefix, then seal all choices on 500 inputs before accessing any per-case grades. Use independent rematching and scoring on changed outputs, reusing unchanged S189 grades. A failure already present in an unchanged case stays in the evaluation.

## Decision

For each method report both reader orders and changes against S189, with whole-design paired intervals from 10,000 bootstrap draws and seed 1212. Report T2, Verified, Joint, primary satisfaction, cut failures, IoU, F1, ordinary and directed transitions, and total excess reduction. Compare primary orders with the unchanged symmetric [exchange criteria](exchange-primary.md). For advancing a safeguard also require neither primary to lose a Verified or Joint case, no decrease in T2 counts or directed net repairs for Emitted, retention of at least 90% of Emitted's previous excess reduction, no increase in cutting failures in either order and at least 15 fewer directed harms on Emitted. If both qualify for further testing, prefer the one retaining more Emitted excess reduction. Do not infer a learned advantage from passing the safeguard check alone.
