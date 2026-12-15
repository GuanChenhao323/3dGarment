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

### From a recovered graph to a verified garment

Each planner supplies a stitch sequence. A shared frozen model draws the contours and a shared reader predicts instructions for that sequence. The structural planner can change which requests the reader sees. On each drawing we score the unmodified contours, equality, the older gather-only lookup, image-conditioned instructions and transferred reference declarations. We evaluate the full five-role lookup separately. See the [outcomes](../reports/bundles_outcomes_scores.csv) and [paired comparisons](../reports/bundles_outcomes_pairs.csv).

All 388 images count in each row. T2 can pass without full correspondence. Strict adds complete initial correspondence. Verified also requires the directed residual check, a cut that passes the geometry checks and a stable match after projection. Joint success requires verification, all instructions correct under the independent reference and satisfaction of the method's own requests. Exact and verified additionally requires exact cyclic topology for a verified design. We use a dash for joint success without an instruction.

The [transition table](../reports/bundles_trace_paths.csv) partitions designs by whether the two planners recover the reference structure. Each design contributes to one of four groups for each structural criterion. A gain in a structural criterion need not coincide with a gain in complete correspondence. The groups describe observed changes and do not identify a causal effect. The [failure counts](../reports/bundles_trace_gates.csv) assign one first failure per design. An earlier failure can mask later ones.

```bash
twice trace_bundle_outcomes "$B" "$B/trace"
for item in scores pairs; do
    cmp "$B/evaluation/all/$item.csv" "reports/bundles_outcomes_$item.csv"
done
for item in gates paths oracle; do
    cmp "$B/trace/all/$item.csv" "reports/bundles_trace_$item.csv"
done
python -B -m pytest -q -p no:cacheprovider tests/test_bundle_{trace,outcome_tables}.py
```

| Planner | Requests | Complete | T2 | Strict | Verified | Joint success | Exact and verified | IoU | Stitch F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | Predicted | 112 | 69 | 54 | 51 | 45 | 35 | .7084 | .6878 |
| Aligned program | Predicted | 133 | 76 | 62 | 58 | 52 | 36 | .7265 | .7188 |
| Joint | Raw | 136 | 0 | 0 | 0 | — | 0 | .7430 | .7673 |
| Joint | Equal | 136 | 74 | 48 | 47 | 23 | 25 | .7386 | .7654 |
| Joint | Gather-only lookup | 136 | 89 | 64 | 63 | 36 | 41 | .7387 | .7614 |
| Joint | Predicted | 136 | 77 | 60 | 57 | 50 | 36 | .7412 | .7606 |
| Joint | Declared diagnostic | 136 | 105 | 73 | 73 | 73 | 46 | .7408 | .7663 |

**Structure and fidelity.** Relative to Fixed, Joint gained the correct panel graph on 68 designs and lost it on seven. Of the 68 gains, 25 gained complete pairing and five gained verification. Across all 388 images, six designs gained verification and none lost it. Against Aligned program, Joint increased IoU by .0147 (95% paired interval .0085 to .0210) and F1 by .0418 (.0251 to .0590). Only one of 32 graph gains also gained verification. Overall three gained verification and four lost it. None of the 26 designs gaining exact topology gained verification. Both models exactly recovered and verified 36 designs, with one gain and one loss.

**Instruction execution.** Replacing equality with predicted requests on the same Joint drawings gained 15 verified outcomes and lost five. The paired difference was 2.58 percentage points (95% interval 0.26 to 4.90). T2 gained 16 and lost 13 (0.77 points, −2.06 to 3.61). The gather-only table verified six more designs than the neural reader, while the neural reader achieved joint success on 14 more. The stronger control keeps ease alongside gathering. All intervals are exploratory and unadjusted for multiple comparisons.

**Where verification stops.** All 388 Joint drawings parsed. Initial correspondence was incomplete on 252. Of the other 136, predicted requests left 79 with excessive directed residual, leaving 57 verified. [Reference substitution](../reports/bundles_trace_oracle.csv) recovered eight designs with incorrect roles or sides and eight with only amount errors, with no verification losses. Of 61 designs whose predicted requests were all correct within tolerance, 11 still failed even with reference substitution. In total 63 complete drawings exceeded the residual tolerance with the reference requests. This does not prove geometric infeasibility. The same solver and motion limits apply in this diagnostic.

**Coverage.** On the 76 unseen structures, Joint achieved one complete match and zero verified outcomes. No design among the 34 unseen panel multigraphs had complete correspondence. Reference substitution yielded one T2 pass on those 34 and no verifications. These two strata overlap. These counts do not support a claim of successful transfer to new structures.

### Can the image reader beat a full five-role table?

We replayed the two five-role tables on the same 388 Joint drawings. A reused request must have the same operations and claims as its source. We recomputed the final correspondence after each distinct solution. The [full scores](../reports/bundles_verification_scores.csv) retain the same number of complete initial matches for all readers (136).

| Reader | T2 | Verified | All instructions correct | Joint success | Fixed seams | Newly failing seams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal | 74 | 47 | 28 | 23 | 3,589 | 81 |
| Gather-only lookup | 89 | 63 | 41 | 36 | 3,602 | 84 |
| Anonymous | 80 | 58 | 62 | 54 | 3,547 | 104 |
| Bundle | 77 | 60 | 61 | 52 | 3,589 | 84 |
| Predicted | 77 | 57 | 61 | 50 | 3,662 | 71 |

The first four columns count designs. The last two count changes on the initially matched seams using fixed reference declarations. Against Anonymous the image reader fixed 115 more seams and damaged 33 fewer. This local advantage did not translate into additional whole-design successes. It gained one verified design and lost two. On joint success it gained none and lost four. With only four discordant pairs the exact two-sided p-value is .125. The [paired percentile interval](../reports/bundles_verification_pairs.csv) excludes zero here because resampling the observed designs cannot generate a gain when none was observed. We do not claim a reliable difference on this endpoint.

Preserving ease in Anonymous compared with the older lookup gained 19 joint successes and lost one, yet lost nine T2 passes and gained none. A checker pass alone does not certify that a drawing carries the intended instruction. None of these readers verified a design among the 76 unseen structures. We keep Anonymous in the subsequent [matched training comparison](edge-messages.md).

### Can the predicted panel identity improve the contours themselves?

We kept Joint's generated graph, its original predicted requests and the primary geometric matcher. For each panel identity and binary boundary mask, we trained a [local linear predictor](../scripts/draw_slot_contours.py) on all training panels with that key. It fits vertex offsets, center, curve parameters and placement using the standardized 1,440-dimensional image feature and an unpenalized intercept. The ridge penalty is 1,440. Each edge uses the most common curve type for that key. Controls use the training mean or shift the image by one position cyclically among the 388 inputs at drawing time only. The slot and mask always come from the original input. At evaluation the panel names are anonymous.

| Contours | Complete | Complete and cut-safe | Matched | Within 3 mm | IoU | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 136 | 131 | 7,843 | 2,519 | .7430 | .7673 |
| Training mean | 117 | 117 | 7,005 | 3,935 | .6030 | .6883 |
| Shifted image | 105 | 105 | 6,170 | 2,962 | .5473 | .6282 |
| Local ridge | 127 | 126 | 7,708 | 3,969 | .7283 | .7503 |

The first two columns count designs. The next two count seams against 11,013 reference requests. All [scores](../reports/bundles_contours_scores.csv) precede projection. The number of matches changes, so the difference in passing seams cannot be interpreted as repaired pairs. Ridge gains 20 complete designs and loses 29 against the original head. It improves IoU against the shifted-image control by .1810, but reduces it by .0148 versus the original head (95% [paired interval](../reports/bundles_contours_pairs.csv) −.0208 to −.0088). None of the four variants recovers complete pairing on any of the 34 new multigraphs. The development rule recorded before scoring required improvements over the original in complete correspondence, IoU and F1 without reducing complete cut-safe designs. The ridge model therefore stops before full projection.

```bash
twice draw_slot_contours "${Roots[@]}" "$Pair" "$B" "$B/contours"
twice grade_slot_contours "$Pair" "$Ref" "$B" "$B/contour_scores"
python -B -m pytest -q -p no:cacheprovider tests/test_slot_contours.py
```
