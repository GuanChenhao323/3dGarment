# Choosing panel boundaries and stitches together

![Structural recovery and instruction recovery on 388 images](../paper/boundary_bundles.svg)

The [earlier aligned model](planned-stitches.md#can-optional-slots-prevent-shifts-in-panel-order) predicts edge counts first. An incorrect number of slots limits what a later partner predictor can fix. We ask whether evidence about likely partners should also change the choice of panel and boundary. The current experiment tests this structural decision on 388 development images, ranks 113–500. Whole-design verification requires a separate geometry and instruction check.

## Representation

For each panel slot the [image model](../scripts/boundary_bundles.py) scores absence and previously observed binary masks around the boundary. A one denotes an edge reserved for sewing. For each pair of slots, including a slot paired with itself, it scores absence and observed groups of links. A group records the indices at both endpoints of each link, which endpoint appears first in the stitch record and whether to flip it. It can contain several stitches. Training checks that recombining the local pieces recovers the entire original action sequence for every example.

The [decoder](../scripts/decode_boundary_bundles.py) chooses one option per group. Let $x_{pi}$ select option $i$ of panel $p$ and $y_{qj}$ select option $j$ of pair $q$. At each possible edge address $e$ on $p$, impose

$$
\sum_i x_{pi} M_{pi}(e) = \sum_{q,j} y_{qj} A_{qj}(e).
$$

Here $M$ indicates a reserved edge and $A$ counts selected endpoints. Maximizing the sum of selected logits thus lets a likely group of links influence both participating boundaries. The anonymous action stream feeds the same downstream contour and instruction models. The discrete vocabulary restricts local choices and allows previously unseen assemblies. It gives no guarantee of arbitrary contour topology or coverage beyond the source library.

- **Independent** takes each maximum separately. An invalid stream is rejected.
- **Fixed** keeps the panel maxima, chooses a maximum scoring set of compatible pair options and releases unclaimed reserved edges as free. A free edge cannot be used. This control measures the combined effect of changing masks and requiring full occupancy.
- **Joint** chooses masks and link groups together with exact coverage. The mixed integer program requires a stitch and at most 320 edge and delimiter actions. The compiler checks its live pointer limit separately. The search uses one thread, zero relative gap and a 2,000-node limit. A failed solve or invalid stream counts as failure.

All three policies use the same logits and image. Joint and Fixed use different search spaces. The external aligned controls use the same projected features, split, backbone, order and training schedule, with different architectures and parameter counts. The bundle network has 1,217,066 parameters, 75 optional panels and 202 pair groups, with 3,050 options including skips. It uses the earlier slot network and loss with 18 epochs on 10,000 training examples. The model sees no reference roster, stitch list or geometry at inference.

## Structural outcomes

[Counts](../reports/bundles_structure_scores.csv) include rejections. Incidence matches a panel multigraph with self-loops and multiplicity. Collapsed additionally requires cyclic order, flip and the presence of free runs. Exact also requires their lengths in edges. These are anonymous structural criteria. They do not check continuous coordinates, seam residuals or physical assembly.

| Method | Valid | Incidence | Collapsed | Exact | Incidence on 34 new graphs | Exact on 34 |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 136 | 112 | 110 | 78 | 0 | 0 |
| Fixed | 388 | 181 | 167 | 106 | 1 | 1 |
| Joint | 388 | 242 | 230 | 134 | 3 | 2 |
| Aligned geometry with global assignment | 388 | 226 | 212 | 126 | 0 | 0 |
| Aligned program with global assignment | 388 | 228 | 211 | 122 | 2 | 0 |

In [paired comparisons](../reports/bundles_structure_pairs.csv), Joint gains 30 exact matches and loses two versus Fixed, +7.22 percentage points (95% paired bootstrap interval 4.64 to 10.05). Against Aligned program it gains 26 and loses 14, +3.09 points (0 to 6.19, unadjusted exact two-sided p = .081). The larger improvement against Fixed concerns a control with the same local scores. The experiment does not establish superiority over the earlier trained model.

The 76 unseen cases use the earlier cyclic topology flag without flip. Among them, 34 have a panel multigraph absent from the training set. An [independent parser](../scripts/audit_boundary_bundles.py) checks all 388 training-membership decisions and re-evaluates the 34 unfamiliar graphs through directed graph isomorphism. Both Joint exact hits survive. Only 32 of 34 have every named component in the training vocabulary. This is a support check for the original naming. Another naming could still match anonymously.

[Named decisions](../reports/bundles_audit_scores.csv) and [anonymous failure stages](../reports/bundles_partition.csv) reveal different errors. Joint identifies the exact panel roster on 304 designs. On 163 of these the number of edges on some panel differs. In 95 cases the anonymous topology agrees through Collapsed, so penalizing any unequal subdivision obscures preserved stitching. For the 34 new multigraphs, all 18 wrong rosters lose incidence. Of the 16 correct rosters, 11 lose incidence at unequal boundary counts and two more with incorrect occupancy. One more design differs in orientation. Free subdivision alone explains none of the 32 exact failures here.

An initial [legacy run](../reports/bundles_legacy_scores.csv) used a different image feature version. Its within-run [paired results](../reports/bundles_legacy_pairs.csv) are retained separately. No architecture comparison against the aligned model uses those features.

## Reproduction

Use the projected feature paths and checkpoints of the [aligned study](planned-stitches.md), including its original training split. Roots contains projected features, anonymous training data, serial fit and Plain fit in order. Slots is the aligned training directory. Prior and PriorGrade are its image-only decode and grading directories. B is a fresh location under the researcher's home directory. Pair and Ref are the paired study and validation references. All private artifacts remain on the research server.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
twice() {
    local script="$1"
    shift
    nice -n 19 python -B "scripts/$script.py" "$@" --first
    nice -n 19 python -B "scripts/$script.py" "$@"
}
twice boundary_bundles "${Roots[@]}" "$Pair" "$B/fit"
twice decode_boundary_bundles "${Roots[@]}" "$B/fit" "$B/blind"
twice grade_boundary_bundles "$Pair" "$Ref" "$B/fit" "$B/blind" "$PriorGrade" "$B/grade"
twice audit_boundary_bundles "${Roots[1]}" "$Pair" "$Ref" "$B/fit" "$B/blind" "$B/grade" "$B/audit"
python -B scripts/partition_boundary_errors.py "$B/grade" "$B/audit" | cmp - reports/bundles_partition.csv
twice draw_boundary_bundles "${Roots[@]}" "$Relations" "$Receiver" "$Vectors" "$PlannedFit" "$B/fit" "$B/blind" "$Slots" "$Prior" "$B/draw"
twice evaluate_boundary_bundles "$Pair" "$Ref" "$B/draw" "$B/grade" "$B/evaluation"
python -B -m pytest -q -p no:cacheprovider tests/test_{boundary_bundles,bundle_tables,slot_incidence}.py
```

The geometry replay compares Fixed, Joint and Aligned program with the same frozen free contour head. Within each drawing it checks raw, equality, an anonymous gather-only lookup, a five-role program reader and transferred declarations. Only the last condition uses reference instructions to solve. The gather-only lookup cannot express ease and must be distinguished from the five-role Procedure table used in the [8B experiment](paired8-results.md).

## Can the selected pair predict an executable instruction?

The geometry model selected one option for every panel pair. We ask whether its retained identity can predict the drafting request at each selected edge. The [readers](../scripts/read_bundle_roles.py) see the same Joint drawing. Neither sees the validation pattern or instructions. Training uses 301,662 declared seams on 10,000 designs.

1. The earlier lookup chooses the stored whole anonymous action stream if known, falling back to the two incident boundary masks, flip, self-attachment and neighboring stitch arrangement. It maps ease to equality. We reconstruct every original request before scoring the new alternatives.
2. **Anonymous** preserves these addresses and distinguishes five roles. Its label is the most frequent of equality, ease on either side and gather on either side. Amounts are medians in logarithmic coordinates among examples with the winning role. We normalize donor identity to opening order before pooling and undo that transformation at prediction time.
3. **Bundle** votes on the same five roles, using the predicted panel pair, its selected group of links and the specific edge indices. It can always look up these options because they come from a training vocabulary. This reader receives generated slot identity, an extra input relative to Anonymous.
4. **Predicted** uses the frozen image-conditioned program reader on the selected anonymous action stream. It predicts instructions on the same geometry. This experiment cannot determine whether training the structure predictor with declarations improves topology.

The [blind replay](../reports/bundles_roles_counts.csv) covers 10,835 generated requests. There are 296 recognized streams. The anonymous fallback defaults to equality at 80 unresolved addresses. The [pre-solve checks](../reports/bundles_claims_scores.csv) use the original geometric assignment. Of 11,013 reference seams, 7,843 match, and 136 of 388 designs have a complete initial pairing. Every input remains in the whole-design denominator. We test amounts on the reference receiver using the [3 mm recovery criterion](rule-recovery.md).

| Reader | Correct instructions | Nonmodal gathers correct | All roles and sides | All instructions |
|---|---:|---:|---:|---:|
| Equality | 6,233 | 0 | 28 | 28 |
| Gather-only lookup | 6,205 | 37 | 58 | 41 |
| Anonymous | 6,406 | 40 | 89 | 62 |
| Bundle | 6,469 | 58 | 83 | 61 |
| Predicted | 6,623 | 155 | 104 | 61 |

Predicted gains 20 designs and loses five against Anonymous on all roles and sides. With numerical tolerance added, it gains four and loses five, a [paired change](../reports/bundles_claims_pairs.csv) of −0.26 percentage points (95% interval −1.80 to 1.29). Of 1,930 requested gathers with a ratio other than 1.1, only 938 initially match. The image reader recovers 155 of those. Anonymous gains 22 complete instruction sets and loses one against the original gather-only table. Omitting ease from the control materially affects the comparison. Having access to generated slot identities alone does not improve whole-design recovery here. These results measure instruction recovery before solving. Independent verification also requires the solved geometry to satisfy the target.

### Additional runs

Use the same directories as above. When evaluating, allow the original geometry replay to finish first. The projection stage reuses identical requests. The independent evaluation checks the original correspondence and rematches changed solutions.

```bash
twice read_bundle_roles "${Roots[1]}" "$Pair" "$B/fit" "$B/blind" "$B/draw" "$B/roles"
twice project_bundle_roles "$B/draw" "$B/roles" "$B/solved"
twice score_bundle_claims "$Pair" "$Ref" "$B/draw" "$B/roles" "$B/grade" "$B/claims"
twice evaluate_bundle_roles "$Pair" "$Ref" "$B" "$B/verification"
twice diagnose_bundle_correspondence "$Pair" "$Ref" "$B" "$B/correspondence_json"
```

### Why can an exact graph still miss a match?

We [replayed correspondence](../scripts/diagnose_bundle_correspondence.py) on the 99 Joint drawings known to have the correct named masks and links. This is a retrospective diagnostic. The primary metric still uses independent centroid-aligned panel and edge assignments. In the second row we substitute predicted slot identities for the geometric panel assignment. The third row additionally restricts edge assignment on each panel to a cyclic shift, minimizing the same sum of sampled edge Chamfer costs. No positions or stitches change. The fourth row is a consistency check using the known boundary indexing.

| Assignment on 99 named-exact drawings | Matched of 2,091 seams | Complete drawings | Matched of 104 seams on two new graphs |
|---|---:|---:|---:|
| Geometric panel and edge matching | 1,791 | 68 | 60 |
| Predicted identity and geometric edge matching | 2,086 | 96 | 101 |
| Predicted identity and cyclic edge matching | 2,091 | 99 | 104 |
| Identity and stored edge index | 2,091 | 99 | 104 |

The [correspondence audit](../reports/bundles_correspondence_scores.csv) identifies a divergence between semantic identity and geometric resemblance. It cannot establish which is more faithful to the requested design. The two new-graph hits remain failures under the original complete-pairing metric. To distinguish repeated shapes from actual geometry errors, measure the cost of retaining identity across all predictions, including incorrect rosters, before interpreting alternative correspondences.

### How much geometric similarity does identity matching give up?

The [identity diagnostic](../scripts/cost_bundle_identity.py) uses every Joint drawing. For each generated slot also present in the reference, we fix that panel correspondence, then minimize total centroid-aligned Chamfer distance among the remaining panels. Both assignments match the same number of panels. Both use the original unrestricted edge matcher. The calculation compares two ways of assigning the same outlines. No geometry is changed.

For each design we subtract the minimum total panel cost from the constrained total and divide the difference by the number of new panel pairs. This is a net cost per changed pairing. A small net cost can conceal a large change for an individual panel. The 1 and 3 mm bins are descriptive distances, separate from the seam tolerance. The [aggregate table](../reports/bundles_identity_scores.csv) stores sums in micrometres. The `gained` row conditions on designs that recover complete correspondence.

```bash
twice cost_bundle_identity "$Pair" "$Ref" "$B" "$B/identity"
python -B scripts/plot_boundary_bundles.py
```

Across all 388 inputs, identity constraints change 1,178 of 3,828 assignments on 211 designs. Matched stitches rise from 7,843 to 9,982 of 11,013. Complete correspondence rises from 136 to 207, with 71 gains and no losses. On 49 gains the net extra cost per changed pairing is at most 1 mm. A further 16 lie above 1 and at most 3 mm, and six exceed 3 mm. Among the 84 designs with an incorrect roster, complete matches rise only from one to three. Of 34 novel panel graphs only one is complete under the identity assignment.

The 71 gains quantify sensitivity to an evaluator that ignores identity. They are not additional generated successes. The comparison uses reference names for scoring, and a predictor without slot names cannot access the same correspondence. We keep the matched count of 136 for the primary Joint comparison. A fair follow-up should give all generators the same assignment rule and report both contour cost and stitch consistency.

### Numerical prediction

A [fixed-role follow-up](bundle-amounts.md) finds that local training amounts and the original proposal contain an acceptable combination on 99 of the 104 role-correct drawings, using an oracle. Blind image-ranked voting recovers all amounts on 67, but loses 49 correct nonmodal gathers across the full cohort. We do not adopt that policy.
