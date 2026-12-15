# Choosing panel boundaries and stitches together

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
