# Training paired lengths through shared vertices

The [instruction study](incident-rules.md) found conflicts even after restoring the original outlines. It also showed that the coordinate model can make a correct program infeasible. Here we ask whether a predicted sewing relation should constrain the length targets **inside** a trainable coordinate decoder. We distinguish agreement among numbers, agreement on the drawn curves, and agreement with the independent reference.

## Controlled intervention

The frozen Plain model uses one image to generate panel boundaries, curves, placement and stitch partners. We reuse the mean-score action choice from [the action study](part-auxiliary.md). The existing independent model predicts the gather direction and ratio. Both learned heads see the same four endpoint states per seam and the same features for the preliminary vertices. No validation declaration enters the image-only forward pass.

A shared two-layer length network sees the four endpoint states in both orders. Each endpoint has 96 frozen features and two predicted coordinate values. A 64-unit SiLU hidden layer produces a scalar z per side. Each positive length estimate is 120 softplus(z) + 0.1 mm. A separate vertex network proposes the starting coordinates. Both networks receive gradients through the ensuing three vertex updates.

| Name | Training | Target used in the vertex update |
|---|---|---|
| Free | Independent side lengths | Both predictions unchanged |
| Late | Same weights and draft as Free | Tie the lengths only at inference |
| Linked | Tie lengths during training | Apply the same tie at inference |
| Direct | Earlier residual supervision | Historical vertex decoder without these updates |

Write the two lengths as a vector l. Set w = (r, 1) for a first-side donor, (1, r) for a second-side donor and (1, 1) otherwise. We retain the earlier approximation of ease by equality. The receiving length is (w · l) / (w · w). Multiplying this scalar by w gives the closest target vector in squared millimetres on that ray. The [earlier intrinsic decoder](intrinsic-seam-lengths.md) instead preserved a product before trying to close the contour. [Receiver messages](receiver.md) provided estimates to a vertex network. The present intervention changes the length targets used by a differentiable placement step.

For each sewn edge, scale its initial chord length by target arc length divided by initial arc length with a 0.1 mm denominator floor. Each iteration requests half the chord discrepancy at either endpoint along the current chord. We average requests at shared vertices, leave vertices without requests in place and limit the cumulative L1 displacement from the initial draft to 10 mm per vertex. A single position per vertex preserves connectivity and closure. It does not enforce the target lengths exactly. Curve parameters remain fixed. The differentiable loss uses the resulting curve lengths, including 12-point quadrature for Béziers. Evaluation remeasures the serialized geometry.

The objective is smooth L1 on the final transformed coordinates plus 0.25 times each of two smooth L1 terms on the internal target lengths and realized lengths relative to training geometry. Both length terms are in units of 120 mm. All three terms use beta 0.1. Both models start at seed 1212 with the same weights, 18 orders of 10,000 designs, 313 updates and 301,662 seams per epoch, AdamW at 0.003, weight decay 0.01, cosine decay to 0.0003 and a unit gradient norm cap. The 128-design two-epoch smoke test precedes the full fit. The small drawing check uses the archived full predictor's instructions. Only full models are scored.

This comparison matches the new trainable heads. Linked also uses the frozen program classifier and amount readout. Their earlier supervision and cost are additional. This is a conditional comparison within a fixed generator, short of the proposal's matched end-to-end test.

## Evaluation

The [dated plan](../reports/daily/2026-12-13.md) fixes Linked versus Free with identical predicted instructions in the downstream solver. Every generated drawing is separately projected with equality alone (suffix `_eq`) and with predicted instructions. The second step has a separate 10 mm L1 limit starting at the realized drawing. The two limits can add up to 20 mm relative to the initial draft. Direct has no internal placement step and only its original projection. We count failures among all 500 images. IoU and stitch F1 give failures zero. CD is conditional on validity. Verification additionally requires complete matching, directed residuals within 3 mm, passing cut checks and stable independent rematching as well as T2.

## Image-only generation

![Predicted seam errors before downstream projection and independently verified designs](../paper/closed_lengths.svg)

All arms retained the same 15 generation failures. The [main table](../reports/closed_lengths_500.csv) reports 485 valid drawings per arm. Complete counts refer to the initial correspondence. The last four columns below use predicted instructions. The exact column also requires exact cyclic structure.

| Decoder | Complete | T2 equal | T2 predicted | Verified equal | Verified predicted | Exact and verified | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 177 | 142 | 163 | 84 | 106 | 74 | 0.70410 | 0.71262 |
| Free | 183 | 125 | 149 | 79 | 101 | 68 | 0.70531 | 0.71865 |
| Late | 184 | 130 | 154 | 78 | 100 | 67 | 0.70559 | 0.72058 |
| Linked | 184 | 125 | 149 | 75 | 98 | 67 | 0.70548 | 0.71689 |

**Training contrast.** With the same downstream policy, Linked gained three verifications and lost six relative to Free, a change of −0.6 percentage points (95% interval −1.8 to +0.6). It gained and lost six T2 passes. The IoU change was +0.00017 (−0.00045 to +0.00080) and the stitch F1 change was −0.00177 (−0.00848 to +0.00483). Late gained two verifications and lost three relative to Free. Linked gained three and lost five relative to Late. The [paired table](../reports/closed_lengths_paired_500.csv) uses 10,000 paired design bootstrap replicates, seed 1212, conditional on one training run. Multiple development comparisons limit inference.

**Execution contrast.** On identical Linked outlines, using predicted instructions instead of equality gained 23 verifications and lost none (+4.6 percentage points, +2.8 to +6.6). On Free the corresponding change was +22 without losses. Combining the decoder and policy changes would give +19 for Linked versus Free with equality. That combined number obscures where the improvement occurred.

**Coverage.** All gains from changing the solver instructions on each of the four geometries came from the 35 designs for which every reference gather ratio rounds to 1.10. None of the eight conditions verified any of the 303 designs with a nonmodal gather. Only 66 of these had complete matching under Linked. The remaining 162 designs have no reference gathers. See the [family counts](../reports/closed_lengths_family_500.csv). In the overlapping subset of 111 unseen graphs, Linked with predicted instructions verified two designs and Free verified three. Neither had an exact and verified design there. An earlier [fixed-ratio control](../reports/part_verify_500.csv) on Direct also reached 106 verified designs. These observations support a role for executing the correct relation type in a limited subset. They give no evidence that the continuous amount head generalizes to the nonmodal subset.

### Where the length agreement disappears

The [internal audit](../reports/closed_lengths_internal_500.csv) compares the target numbers, the initial draft and the realized curves against **the same predicted instructions** on all 13,078 pairs. The first three numeric columns count errors above 3 mm. The two gap columns average the absolute distance of each edge length from its target over 26,156 edges. All measures precede downstream projection.

| Decoder | Target | Draft | Realized | Draft gap (mm) | Realized gap (mm) |
|---|---:|---:|---:|---:|---:|
| Free | 7,310 | 10,125 | 7,692 | 14.10 | 6.82 |
| Late | 0 | 10,125 | 5,952 | 15.13 | 7.69 |
| Linked | 0 | 10,226 | 6,326 | 15.77 | 8.20 |

The Linked targets all obey the predicted ratios, but 48.4% of realized pairs violate them. The mean per-design maximum displacement in that update was 9.99 mm. The mean absolute difference between the differentiable length estimate and the serialized measurement was below 0.001 mm per edge. Numerical quadrature is unlikely to explain this gap.

For an independent check we transfer the reference to the realized drawing and hold those matches fixed when looking back at its draft. Then track the same matches through downstream projection. Counts in different rows use different match sets.

| Decoder | Matched | Over on draft | Fixed by placement | New in placement | Over on realized | Fixed by solver | New in solver | Over after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Free | 9,088 | 6,635 | 2,581 | 540 | 4,594 | 3,146 | 53 | 1,501 |
| Late | 9,098 | 6,643 | 3,223 | 225 | 3,645 | 2,255 | 49 | 1,439 |
| Linked | 9,061 | 6,700 | 3,264 | 197 | 3,633 | 2,322 | 62 | 1,373 |

Linked had 128 fewer residual violations than Free after projection, or −0.256 per design (−0.448 to −0.074), without improving verification. The historical Direct arm ended with 1,256 violations on 8,980 matched pairs.

## Known addresses on 111 unseen graphs

This [diagnostic](../reports/closed_lengths_given_111.csv) supplies the correct anonymous action sequence, including partners. The model still predicts geometry and instructions. We verify that removing every relation label leaves the sequence unchanged. The independent evaluator uses true addresses. In the declaration intervention, only the gather roles and ratios are supplied to the target projection. In the source-length intervention both raw edge lengths are measured from the original geometry. Neither procedure replaces draft coordinates, directions or curve types.

| Start and intervention | Over / 4,716 | Blocked alone | Coupled failures | Feasible / 111 | Feasible / 93 nonmodal | Joint / 111 |
|---|---:|---:|---:|---:|---:|---:|
| Direct control | 2,876 | 88 | 5 | 18 | 6 | 11 |
| Free draft | 3,885 | 106 | 2 | 3 | 1 | 1 |
| Free | 3,099 | 94 | 2 | 15 | 5 | 7 |
| Free with late tie | 2,710 | 93 | 2 | 16 | 6 | 9 |
| Free with declared gathers | 2,690 | 92 | 2 | 17 | 7 | 9 |
| Free with source lengths | 3,215 | 96 | 5 | 10 | 4 | 4 |
| Linked draft | 3,866 | 105 | 4 | 2 | 1 | 1 |
| Linked | 2,735 | 94 | 3 | 14 | 5 | 8 |
| Linked with source lengths | 3,234 | 94 | 7 | 10 | 4 | 4 |

Feasible means that all reference requirements can hold simultaneously after a further 10 mm adjustment under the original sewn-direction restrictions. Joint additionally requires the predicted instructions. Even with supplied actions none of the nine rows reaches joint feasibility on the 93 nonmodal designs. The [paired table](../reports/closed_lengths_given_paired_111.csv) records 92 designs with fewer violations under Linked than Free and 15 with more, a reduction of 3.28 per design (95% paired interval 2.61 to 3.97). Linked gained two feasible designs and lost three. Replacing Linked targets with the exact source lengths increased violations on 98 designs and reduced them on seven. This substitution can request large changes in overall scale while leaving little room to correct relative lengths. Original patterns can also contain violations. The substitution is not an upper bound.

### A necessary movement bound

For an initially straight edge with chord vector d, allow its endpoints to move independently in L1 balls of radius B. Its possible length lies between the Euclidean distance from d to the L1 ball of radius 2B and the maximum Euclidean norm at the four translated corners. For two straight edges, minimize the directed reference error over their two intervals. A minimum above 3 mm rules out that pair even if it can rotate and its neighbors impose no constraints. We allow another 0.01 mm per endpoint for floating point round trips. The bound applies to the current draft and unchanged straight edge types. It says nothing conclusive when the interval test passes.

Of 4,716 pairs, 3,454 were straight on both sides. At B = 20 mm, [the two-stage bound](../reports/closed_lengths_bound_111.csv) rules out 46 Free drafts and 44 Linked drafts. Among the 104 designs whose original outlines were reference-feasible, 40 and 38 were still ruled out. On Linked drafts there were 137 such pairs, including 83 gathers, 44 equalities and 10 ease requirements. Even a hypothetical radius of 40 mm would leave 18 Linked drafts with a straight pair obstruction. The 30 and 40 mm columns are bounds only. No evaluated solver received those budgets.

### Replace the first update

The [step comparison](../reports/closed_lengths_step_111.csv) holds each draft fixed and replaces the three placement iterations with the existing guarded 10 mm projection using either predicted or declared instructions. We then test the same remaining 10 mm of reference feasibility. The alternative first step fixes sewn directions, can turn unsewn straight edges and protects existing passes and cuts. The learned placement can rotate sewn edges. The two updates have different degrees of freedom.

| Draft | First update | Over / 4,716 | Feasible / 111 | Joint / 111 | Cut failures |
|---|---|---:|---:|---:|---:|
| Free | Trained | 3,099 | 15 | 7 | 39 |
| Free | Predicted projection | 1,936 | 11 | 7 | 40 |
| Free | Declared projection | 1,621 | 16 | 7 | 41 |
| Linked | Trained | 2,735 | 14 | 8 | 41 |
| Linked | Predicted projection | 1,902 | 10 | 7 | 44 |
| Linked | Declared projection | 1,649 | 16 | 7 | 45 |

For each draft family the predicted projection gained one feasible design and lost five relative to the trained step. With full references, a separate single minimum-radius solve starting at either draft found 18 feasible designs within 20 mm. That solve fixes sewing directions throughout and skips the intermediate guard. Its result is neither a blind score nor an upper bound for a system that also changes directions.

## Decision

Retain Direct and the predicted solver policy as controls. Do not replace them with Linked. Enforcing compatible internal lengths did reduce the count of violations relative to Free. Moving the constraints earlier did not improve whole-design verification. A large share of failures are already outside the available displacement from the generated draft, even after relaxing closure. Subsequent local adjustment alone has limited scope.

The next decision is whether to predict panel geometry and its reference frame jointly with seam dimensions at the initial drawing stage. Compare a decoder that places the initial edges from shared receiving lengths and free edge directions against an equally sized independent-edge decoder, with a common closure and the same final movement limit. Check the raw straight-pair bound, complete matching and independent verification alongside IoU before proceeding to the sealed 2,000-input test. Keep image-conditioned role and amount errors visible separately. No physical outcomes are claimed.

## Relation to generation and refitting

[Cao et al., Section 4.2](https://arxiv.org/html/2601.17740v1) include seam length consistency in an optimization for refitting with a target garment mesh. Their [project and code](https://github.com/Cao-Cong0/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields) separate implicit panel generation from stitch prediction. Our image-only comparison has no target mesh and asks whether the generator's directed ratios should determine material length targets. [Computational Pattern Making](https://igl.ethz.ch/projects/computational-patternmaking/) accounts for seam symmetry and flattening distortion starting from 3D geometry. These are different information settings. Neither is reported as a reproduced baseline.

## Reproduction

Use the environment and variables from [the preceding study](incident-rules.md#reproduction) and an empty server home output path. `args` contains features, training data, serial checkpoint, Plain checkpoint and relation heads. `Rcv` holds the archived receiver fits. Keep the full per-case proofs, weights and geometry on the server.

```bash
set -e
H="$V/closed_lengths"
mkdir -p "$H"
for mode in small full; do
  opts=()
  if [[ "$mode" == small ]]; then opts=(--small); fi
  "${py[@]}" scripts/train_closed_lengths.py "${args[@]}" "$Rcv/$mode/fit" "$H/$mode" "${opts[@]}"
done
draw=("$A/full/pred" "$Rcv/full/draw" "$V/draw")
"${py[@]}" scripts/draw_closed_lengths.py "${args[@]}" "$Rcv/small/fit" "$H/small" "${draw[@]}" "$H/pilot" --first --workers 2
for flag in --first ""; do
  "${py[@]}" scripts/draw_closed_lengths.py "${args[@]}" "$Rcv/full/fit" "$H/full" "${draw[@]}" "$H/draw" --workers 3 $flag
  "${py[@]}" scripts/grade_closed_lengths.py "$PAIR" "$REF" "$Rcv/full/draw" "$V/draw" "$V/grade" "$W/replay" "$H/draw" "$H/grade" --workers 4 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/check_closed_targets.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$PAIR" "$W/given" "$W/addresses" "$H/draw" "$H/check" $flag
  "${py[@]}" scripts/audit_closed_reach.py "$PAIR" "$W/given" "$W/addresses" "$H/check" "$H/reach" $flag
  "${py[@]}" scripts/compare_closed_step.py "$PAIR" "$W/given" "$H/check" "$H/reach" "$H/step" $flag
done
```

The repository includes only aggregate CSVs from grade, check, reach and step. To check the totals locally use `python -B -m unittest discover -s tests -p test_closed_length_tables.py`. The paired tables report method minus control in millionths. A change in counts is divided by the number of designs. The worst-error contrast is in millionths of a millimetre.

The [next experiment](panel-vectors.md) enforces paired length relations on directed edge vectors before integrating them to a closed panel. It measures changes in the final outline and independent verification.
