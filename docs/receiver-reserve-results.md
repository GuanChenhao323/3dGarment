# When accurate requests still miss their seam targets

[Preliminary trace protocol](request-transfer-audit.md) · [Projection protocol](receiver-reserve.md) · [Solver](../scripts/reserve_receiver_error.py) · [Independent evaluation](../scripts/grade_receiver_reserve.py)

## Where the numerical gains went

The [previous comparison](contour-amount-results.md) replaced the numerical parameters on identical 8B Program drawings. Here we take the first failed requirement in each row, keeping all 500 designs. The initial correspondence is incomplete for 374 designs including the 32 rejections. The following partition shows the remaining 126. Wrong program includes any error of type, donor or amount. Own fails the solver's own 3 mm test. Transfer passes both previous tests but misses an independent 3 mm residual. The remaining checks are cutting, T2 and geometric rematching in that order.

| Frozen policy | Wrong program | Own | Transfer | Cutting | T2 | Rematch | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Procedure | 62 | 3 | 1 | 0 | 2 | 0 | 58 |
| Procedure + Contour | 57 | 4 | 5 | 0 | 1 | 0 | 59 |
| Emitted | 59 | 3 | 0 | 0 | 0 | 0 | 64 |
| Emitted + Frequency | 54 | 4 | 4 | 0 | 2 | 0 | 62 |
| Emitted + Contour | 54 | 3 | 5 | 0 | 1 | 0 | 63 |

With Emitted roles, Contour gained six complete instruction sets and lost one. All six new successes complied with the predicted operations. Four missed an independent seam length, one failed at T2, and one passed jointly. The four lost verifications included one wrong program, two transfer failures and one further T2 failure. Eight previously acceptable independent residuals became too large across those four designs, each at an address with a changed command. This localizes where failures appeared. Moving shared endpoints can still affect more than one edge.

Across all complete assignments, Emitted + Contour had 25 seams with the correct operation, donor and amount within tolerance, and a passing own residual, but a failing independent length. Twelve were ease caps and thirteen were gathers. In thirteen cases the own residual was at least 2.98 mm. See [first failures](../reports/relay_stages.csv), [seam counts](../reports/relay_causes.csv) and [overlapping changes](../reports/relay_events.csv). A zero in the cutting column above does not imply zero cutting errors elsewhere.

## A controlled correction

A predicted gather ratio can be close enough to the target while placing the solved seam near the wrong end of its tolerance interval. The [signed error identity](receiver-reserve.md#derivation) separates these contributions. We compare tightening every directed constraint to 0.99 mm with adding inequalities at both extremes of the allowable reciprocal ratio. Both steps use the predicted requests only. The second uses the currently projected receiver as a proxy for the unavailable true length. We never change the type, donor, number, panel list, stitch address or evaluation tolerance. The cumulative displacement per vertex from the raw generated drawing stays at most 10 mm in L1. Exact copies retain their original grades. The independent checker recomputes the initial assignment and rematches changed drawings.

## Paired results

Counts use all 500 development designs. Full requires every request to match at the initial assignment. Joint additionally requires own compliance and independent verification. The last two columns are means on all inputs. Cut counts failures. See the [scores](../reports/reserve_scores.csv), [correction decisions](../reports/reserve_status.csv) and [paired differences](../reports/reserve_effects.csv).

| Request source | Projection | Full | T2 | Verified | Joint | Cut | IoU | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Emitted + Contour | Original | 72 | 105 | 73 | 63 | 39 | 0.67153 | 0.60876 |
| Emitted + Contour | Tight | 72 | 110 | 78 | 68 | 39 | 0.67134 | 0.60816 |
| Emitted + Contour | Reserve | 72 | 112 | 79 | 69 | 39 | 0.67125 | 0.60828 |
| Procedure + Contour | Original | 69 | 105 | 72 | 59 | 36 | 0.67172 | 0.60651 |
| Procedure + Contour | Tight | 69 | 109 | 77 | 64 | 36 | 0.67156 | 0.60694 |
| Procedure + Contour | Reserve | 69 | 111 | 78 | 65 | 36 | 0.67151 | 0.60757 |
| Emitted | Original | 67 | 108 | 76 | 64 | 38 | 0.67116 | 0.61048 |
| Emitted | Tight | 67 | 109 | 77 | 64 | 38 | 0.67104 | 0.61090 |
| Emitted | Reserve | 67 | 111 | 78 | 64 | 38 | 0.67100 | 0.61114 |
| Procedure | Original | 64 | 104 | 73 | 58 | 30 | 0.67192 | 0.60974 |
| Procedure | Tight | 64 | 105 | 74 | 60 | 30 | 0.67186 | 0.60959 |
| Procedure | Reserve | 64 | 109 | 76 | 61 | 30 | 0.67188 | 0.60959 |

Tight and Reserve attempt one guarded step only on drawings that already satisfy every predicted request. For Emitted + Contour, 32 were rejected at generation, 275 were ineligible, and the other 193 were available for correction. Tight changed 108 and Reserve changed 126. The unchanged equality threshold is 3 mm. The 0.99 mm threshold on directed requests is a target for the extra step. Acceptance requires strict improvement in total excess, without requiring the step to reach its target. Across the eight corrected rows 770 policy applications changed drawings, corresponding to 538 distinct corrections after reuse within a design.

The primary difference was **one additional joint success and zero losses** for Reserve over Tight on Emitted + Contour, or 0.2 percentage points (paired bootstrap 95% interval 0.0 to 0.6). Against Original, Tight gained five and lost zero (1.0 points, 0.2 to 2.0), and Reserve gained six and lost zero (1.2 points, 0.4 to 2.2). Neither introduced a cutting failure in this comparison. Both retained mean IoU and F1 within .001 of Original. The intervals use 10,000 design resamples with seed 1212 and describe only this development comparison.

## Are these the same designs?

The [post hoc overlap check](../reports/reserve_overlap.csv) joins the [sealed records](../scripts/check_reserve_overlap.py) by rank, original prediction and grade hashes and reconciles all original scores. Gains are relative to the same request source before correction, except for the final two columns which use the original Emitted model.

* For Emitted + Contour, Tight recovered four transfer failures and one T2 failure. These were exactly the five newly correct instruction sets that had failed execution. Together with the one already passing, all six new sets now pass jointly. Reserve repaired one additional transfer error on a design whose original Emitted instructions were already correct.
* With Contour amounts, the same five designs gained joint success under both role sources for Tight. The same six did so for Reserve. Independent verification gains also coincided in each comparison. Counting these as separate replications would double count the evidence.
* Holding Contour and the correction fixed, Emitted beat Procedure on four designs and lost none for joint success, but only one and none for independent verification. It had three more cutting failures in aggregate. With the original model numbers, both corrections left Emitted joint success at 64.
* Against the untouched Emitted pipeline, Emitted + Contour with Tight gained six and lost two. With Reserve it gained six and lost one. These comparisons change both numerical readout and execution. They cannot isolate either effect.

## Decision

Reserve missed the registered minimum of two additional joint successes over Tight. Keep Tight as a simple control. Do not advance Reserve or replace the frozen evaluation. For Emitted + Contour, only 69 designs had both an entirely correct program and a projection eligible for this step. Tight reached 68 and Reserve reached all 69. With eligibility fixed, even a perfect follow-up step could gain at most one over Tight. This ceiling is specific to the intervention. The 374 incomplete assignments and 54 erroneous programs lie outside its reach. An [earlier reachability check](paired-stitch-reach-results.md) found only 10 additional verified Program drawings after supplying the correct links and commands on initially incomplete drawings with the original contour assignment. The next fair comparison needs to give the [independent Geometry generator](paired8-results.md) the same numerical estimator and correction. The present rows all use Program drawings.

## Reproduction

Use the [previous environment and archives](contour-amount-results.md#reproduction-and-checks), including the shell function `twice`. Each new stage runs on the first eight ranks before processing the full set. The audit uses stored independent grades. The projection uses no reference file. Only the independent grading stage loads reference designs for the corrected drawings.

```bash
twice scripts/audit_request_transfer.py "$val" "$draw" "$out"
twice scripts/reserve_receiver_error.py "$val" "$draw" "$out"
twice scripts/grade_receiver_reserve.py "$val" "$refs" "$draw" "$look" "$out"
nice -n19 "$py" -B scripts/audit_request_transfer.py "$val" "$draw" "$out" --published
nice -n19 "$py" -B scripts/grade_receiver_reserve.py "$val" "$refs" "$draw" "$look" "$out" --published
nice -n19 "$py" -B scripts/check_reserve_overlap.py "$out" | cmp - reports/reserve_overlap.csv
```

For an existing study run only the last three checks. The [daily record](../reports/daily/2026-12-20.md) identifies the archives. No held-out results entered this analysis.
