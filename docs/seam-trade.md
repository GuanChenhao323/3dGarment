# Which correct requests fail during projection?

We reuse the [four amount readouts](gather-contrast.md), the same 500 generated designs and the same 711 initially matched nonmodal gathers with correct predicted type and direction. This is a post hoc mechanism study. An independent reference is available to the diagnostic LP and scorer only.

## Signed error on the projected drawing

Let D₀ be the raw donor length, D and B the solved donor and receiver lengths, u the declared inverse ratio and v the predicted inverse ratio. An initially correct request satisfies D₀ |u − v| ≤ 3 mm. A loss occurs if |D u − B| > 3 mm. We split the signed final error exactly.

    D u − B = (D v − B) + D (u − v)

The first term measures how closely the returned drawing implements the model's own instruction. The second measures the effect of the ratio discrepancy at the new donor length. Either can exceed tolerance alone. Two smaller terms can also add to a violation.

| Model | Requests | Losses | Projection only | Amount only | Both | Neither alone |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 122 | 40 | 38 | 0 | 1 | 1 |
| Absolute | 127 | 43 | 33 | 5 | 2 | 3 |
| Random | 139 | 46 | 38 | 4 | 0 | 4 |
| Within | 130 | 39 | 35 | 3 | 0 | 1 |

## Per-seam feasibility with privileged information

For each loss we start from the initial drawing. Stitched edges retain direction and shape under scaling. Unstitched straight edges may rotate. The first LP minimizes maximum L1 motion while satisfying the one reference within 3 mm. We then add its predicted counterpart, all predictions that passed on the original solution, and finally all previously satisfied reference seams. The table reports the first obstruction at 10 mm. We separate two necessary single-edge tests before attributing failure to contour closure. The first allows arbitrary rotation under similarity scaling and ignores interior movement. The second fixes direction and bounds length using curve support. Neither rules out different initial geometry or richer deformation families.

| Model | Even rotating fails | Fixed direction fails additionally | Closure | Own prediction | Retaining predictions | Retaining references | Feasible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent | 12 | 4 | 0 | 3 | 0 | 0 | 21 |
| Absolute | 13 | 5 | 0 | 1 | 1 | 0 | 23 |
| Random | 14 | 4 | 0 | 0 | 0 | 0 | 28 |
| Within | 10 | 6 | 0 | 0 | 1 | 0 | 22 |

The first feasibility test tolerates 0.00001 mm of numerical error. Of 22 within witnesses, 21 introduced no new cutting or degeneracy failure but only one passed every unrounded comparison to 3 mm. We therefore repeated the witness search with every retained relation and the focal pair tightened to 2.99 mm. Each witness targets one loss. Summing witnesses cannot establish simultaneous feasibility or whole-pattern verification.

See [loss counts](../reports/gather_loss_500.csv) and [cross-tabulation](../reports/gather_loss_cross_500.csv).

## Blind second projection

We preserve the image-generated pattern, the original solver output as fallback, and the 10 mm allowance measured from the **original** vertices. For each predicted seam let c be its old solved residual and z its new residual. A plain seam has target g = 2.99 mm. Gathers target g = 0. Every seam has slack s constrained by z ≤ g + s and 0 ≤ s ≤ max(c − g, 0). Previously passing seams remain within tolerance. A failed seam can never worsen beyond c.

For each c > 3 we add a binary variable b and constrain g + s ≤ 2.99 + (c − 2.99)b. The objective minimizes the number of b = 1, breaking ties with total slack plus 0.02 times summed vertex L1 movement. A weight larger than the upper bound on this secondary cost gives the integer term priority. The decoder checks actual gains at 3 mm, displacement, cuts and degeneracy and falls back to the original solution on failure. We recheck predicted residuals and recompute independent metrics and assignments on each accepted change. Unchanged patterns reuse their sealed grades. The held-out reference never participates in this decision.

## What changed?

| Rule | Accepted designs | Guard fallbacks | Extra predicted hits | Reference gains / losses | Matched violations before → after | Verified / 500 |
|---|---:|---:|---:|---:|---:|---:|
| Equality | 6 | 19 | 27 | 16 / 0 | 1,473 → 1,457 | 79 |
| Predicted roles at 1.10 | 7 | 17 | 43 | 8 / 0 | 1,385 → 1,377 | 102 |
| Independent | 3 | 10 | 57 | 17 / 0 | 1,317 → 1,300 | 102 |
| Within | 4 | 13 | 58 | 19 / 0 | 1,301 → 1,282 | 102 |

All originally verified designs retained their status and none were added. T2 stayed at 138 for equality and 158 for the other three. Within changed IoU from 0.720381 to 0.720377 and pairing F1 from 0.703105 to 0.703308. None of the four arms changed even one reference outcome on the fixed subset of 711 nonmodal gathers. The remaining reference gains were concentrated on very few designs.

At 2.99 mm all 22 within and all 21 independent witnesses remained feasible, with 21 and 19 respectively passing the no-new-failure check. These interventions can redistribute error across other unresolved constraints. The blind count objective imposes additional limits on those errors.

## Which residual caps eliminate feasible witnesses?

For each of the interior-feasible cases we first require the focal prediction and reference, every satisfied prediction, and every satisfied reference at 2.99 mm. We then restore the old slack cap on the already satisfied predictions, on the unsatisfied predictions, or on both. Equality below 2.99 may still move within the original dead zone. The [cap comparison](../reports/seam_hits_caps_500.csv) uses feasibility before the cutting guard. It also reports results restricted to the original clean witnesses.

| Model | Neither | Satisfied only | Unsatisfied only | Both |
|---|---:|---:|---:|---:|
| Independent | 21 | 18 | 11 | 1 |
| Within | 22 | 19 | 14 | 4 |

There is interaction. For within, individually applying the caps on satisfied and failed predictions eliminates three and eight targets respectively. Applying both eliminates 18. A different feasible solution can change the cut result even with the same inequalities. We therefore distinguish the existence of a geometric solution from the cut check on a particular witness.

### Reallocating unresolved errors

The follow-up changes one set of bounds. For a predicted seam that missed, use the largest residual permitted by independent edge-length intervals plus 0.00001 mm, or its original residual if larger, with the same numerical margin. For a gather with ratios expressed as u = 1/r, donor interval [a,A] and receiver interval [b,B], the upper bound is max(uA − b, B − ua). The former caps on satisfied seams, integer priority, motion budget, secondary cost, and guard stay fixed. We measure excess distance as max(0, residual − 3 mm), summing positive and negative changes separately.

| Rule | Changed designs | Predicted gains | Reference gains / losses | Nonmodal hits before → after | Violations after | T2 | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equality | 160 | 507 | 159 / 9 | 34 → 39 | 1,323 | 138 | 79 |
| Fixed 1.10 | 146 | 456 | 130 / 6 | 32 → 34 | 1,261 | 158 | 102 |
| Independent | 144 | 416 | 132 / 5 | 96 → 96 | 1,190 | 158 | 102 |
| Within | 136 | 401 | 130 / 5 | 107 → 109 | 1,176 | 158 | 102 |

The arm-specific baseline is the original soft solution throughout. Reference gains and losses use the same 8,947 matches. Nonmodal hits use the fixed 711 addresses even for equality. Within recovered five of its 39 lost requests. On the 711 addresses it gained seven and lost five. The original independent readout recovered four of 40 and lost one previously successful correct request. No design changed T2 or verification under any arm.

For within, 74 designs had fewer violations, three had more and 423 tied. The paired change was −0.250 violations per input (95% design bootstrap interval −0.324 to −0.186). IoU reached 0.720473 and stitch F1 reached 0.703934. Reference excess fell from 38,581.090 to 38,088.569 mm across all matched seams. However 177 reference excesses increased by more than 0.00001 mm and the largest increase was 30.874 mm. Total excess against the predictions themselves **rose** from 108,535.901 to 109,350.295 mm. Counting successful constraints alone hides concentrated violations.

[Whole-design scores](../reports/seam_trade_500.csv), [paired changes](../reports/seam_trade_paired_500.csv), [transitions](../reports/seam_trade_audit_500.csv) and [excess costs](../reports/seam_trade_costs_500.csv) retain all failures and fallbacks. Summed distances in the cost table round once per design to micrometres. No solver timed out. The first full blind pass took 96.9 seconds and the relaxed version 319.6 seconds on the shared server, from the full input stamp to the seal after the prefix run. These are unreplicated elapsed times. We retain the original solver for future comparisons.

## Whole-design ceiling under the acceptance rule

Both decoders accept a change only if all previously passed predictions still pass and at least one previously failed prediction now passes. Can this condition itself obstruct independent verification? We start with the 57 designs that have complete initial matching and a nonmodal gather. No original solution verified one of these. A necessary condition for a new verified design is that all reference rules on the initial matches hold, along with the previously passing predictions. For each remaining case we add one failed prediction at a time and ask if **any** such extension is feasible. We relax all tighter caps, cutting, rematching and optimization preferences. We retain the 10 mm motion family and use the numerical 3 mm feasibility LP.

| Rule | Complete nonmodal | Reference feasible | Also protecting passed predictions | Also gaining at least one prediction |
|---|---:|---:|---:|---:|
| Equality | 57 | 21 | 16 | 5 |
| Fixed 1.10 | 57 | 21 | 11 | 4 |
| Independent | 57 | 21 | 3 | 1 |
| Within | 57 | 21 | 3 | 1 |

Of the 39 lost within requests, 13 belong to those 57 complete designs, and only one to the 21 reference-feasible designs. A strong local recovery on this subset could therefore coexist with negligible garment-level change. This [upper bound](../reports/seam_acceptance_bound_500.csv) applies to the two acceptance rules on these frozen drawings. It does not restrict a generator that changes the initial outline, pairing or declaration.

### Direct incompatibility on one pair

For each of the 21 reference-feasible designs we tested every already satisfied prediction against its matched reference alone. The closed panels, directions, and motion bounds remain active. If the pair was compatible, we also checked the prediction against all reference rules. When a full set was feasible, feasibility of its subsets followed directly.

For both learned arms, each of the 18 eliminated designs already had a direct conflict at a single stitch. Keeping only satisfied equality predictions left 17 of 21 designs feasible. Keeping only satisfied gather predictions left five. Among correctly directed gathers, 31 independent and 32 within predictions directly contradicted the amount at that stitch. Each count spans 14 designs. Missed gathers produced nine direct conflicts on four designs, reversed direction one on one design, and an ease mismatch one on one design per arm. Categories overlap by design. One further missed gather per arm conflicted with the complete reference but was locally compatible. See the [design partition](../reports/protected_conflicts_500.csv) and [seam breakdown](../reports/protected_conflicts_detail_500.csv).

This is a failure of relying on achieved predicted constraints as guarantees of correctness. It is especially visible when the relation and donor are correct but the numerical amount is wrong. We should distinguish a declared production instruction, which a solver is expected to enforce, from an estimated amount whose reliability must be established on held-out examples. This analysis uses the original assignment and exact reference declarations for diagnosis only.

## Relation to image-based sewing pattern generation

Cao et al. [learn sewing patterns as implicit fields](https://arxiv.org/html/2601.17740v1) and use edge geometry and global context to infer stitches. Their [released inference code](https://github.com/Cao-Cong0/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields/blob/code/Pattern_extraction/src/infer_stitch_simulate.py) includes edge-pair filtering. Their paper also describes subdivision for converting many-to-many stitches to one-to-one correspondences. Our diagnostic fixes a one-to-one address and separately checks the permissible length relation on that pair. The 14 designs with incompatible amounts despite correct direction motivate evaluating this quantity even when connectivity is available. We did not run their implementation as a baseline here.

## Reproduction

Complete the [amount comparison](gather-contrast.md#reproduction) first. Reuse its environment, paths and sealed first-eight and full archives. Write to fresh directories in the private home directory.

```bash
set -e
d="$C/full"
H="$C/count"
for flag in --first ""; do
  "${py[@]}" scripts/trace_gather_losses.py "$Rcv/full/draw" "$Rcv/full/grade" "$d/pred" "$d/grade" "$d/audit" "$H/loss" $flag
  "${py[@]}" scripts/predict_seam_hits.py "$Rcv/full/draw" "$d/pred" "$H/pred" $flag
  "${py[@]}" scripts/grade_seam_hits.py "$PAIR" "$REF" "$Rcv/full/draw" "$Rcv/full/grade" "$d/pred" "$d/grade" "$d/audit" "$H/loss" "$H/pred" "$H/grade" $flag
  "${py[@]}" scripts/audit_hit_caps.py "$Rcv/full/draw" "$Rcv/full/grade" "$d/pred" "$H/grade" "$H/caps" $flag
  "${py[@]}" scripts/redistribute_seam_error.py "$Rcv/full/draw" "$d/pred" "$H/trade" $flag
  "${py[@]}" scripts/grade_seam_trade.py "$PAIR" "$REF" "$Rcv/full/draw" "$Rcv/full/grade" "$d/pred" "$d/grade" "$d/audit" "$H/trade" "$H/trade_grade" $flag
  "${py[@]}" scripts/bound_seam_acceptance.py "$Rcv/full/draw" "$Rcv/full/grade" "$d/pred" "$d/grade" "$d/audit" "$H/loss" "$H/bound" $flag
  "${py[@]}" scripts/locate_protected_conflicts.py "$Rcv/full/draw" "$Rcv/full/grade" "$d/pred" "$d/grade" "$H/bound" "$H/conflicts" $flag
done
```

In the [design table](../reports/seam_hits_500.csv), original is the previous solution and stats is the second pass including fallbacks. [Paired changes](../reports/seam_hits_paired_500.csv) use 10,000 design resamples. The [audit](../reports/seam_hits_audit_500.csv) reports predicted gains, independent changes on original matches, the common 711-seam subset, and interior witnesses. Request-specific recovery and witness fields apply only to independent and within. The simultaneous column counts designs where the blind result satisfies all focal witness seams for that design. This does not require their other retained constraints to pass.

The [risk and posterior projection study](gather-risk.md) asks which conflicting amounts can be identified without reference access, then measures their effect on both edge lengths.
