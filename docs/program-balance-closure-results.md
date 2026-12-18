# When independent seam lengths must share a panel

The [length study](program-edge-balance-results.md) evaluated pairs independently. A panel must realize all its edges at once. We [redrew the same outlines](program-balance-closure.md) under five policies and kept the original as a control. Neither reference lengths nor correspondences were available during drawing. All six rows use the same Program scaffold and predicted stitch pairs. There were 32 rejected generations and 468 successful constructions in each row.

![Design counts before and after panel closure](../paper/balance_closure.svg)

**Independent** and **Closed** both test complete directed length recovery on the original assignment. The first uses the ideal pairwise lengths. The second measures curves on the returned outlines. **Rematched** repeats the check after computing panel and edge assignments from scratch. **Clean** also requires T2 and no cutting failure. **Clean + rules** always checks the original Emitted declarations for independent correctness and actual compliance, even when a different rule source supplied the length predictions. This is a common probe of each shape. It is not a joint score for the other rule sources.

## Common construction

For chord vectors x, initial vectors c and desired chord lengths h on sewn edges, the objective is the sum of squared errors (‖x‖ − h)² over sewn edges plus 0.01 times the sum of ‖x − c‖² over all edges. Each target preserves its original ratio between arc length and chord length. In one update let y be the weighted mean of the target vector at the current angle and the initial vector. For an unsewn edge y is its initial vector. We project to zero sum by subtracting a fraction of the total closure error from each edge, proportional to its inverse weight. This solves the quadratic step at fixed directions. The original centroid fixes translation. Twenty updates do not guarantee a global optimum.

Similarity transforms carry the curve controls and arc radii to the new endpoints. Every redraw is subject to the same 40 mm per-vertex L1 limit in construction. This is a separate generation experiment with **no** subsequent projection in its reported scores. The frozen E1 endpoint solver allows 10 mm from its own input. Its results cannot be compared as if the budgets were identical.
## What survived

| Source | T2 | Cut failures | Clean | Clean + rules | Mean IoU | Stitch F1 | Mean max. move (mm) | Over 10 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 83 | 11 | 58 | 50 | .67392 | .61730 | 0 | 0 |
| Blind | 76 | 63 | 53 | 45 | .66284 | .60178 | 21.95 | 290 |
| Shift | 84 | 64 | 55 | 49 | .65759 | .59965 | 25.95 | 330 |
| Procedure | 88 | 59 | 56 | 50 | .66202 | .60167 | 24.18 | 308 |
| Emitted | 102 | 61 | 67 | 56 | .66131 | .60065 | 23.36 | 298 |
| Direct | 131 | 64 | 77 | 68 | .65952 | .60644 | 24.16 | 307 |

Direct gained 24 clean drawings and lost five relative to Raw. Emitted gained 14 and lost five. Direct passed 12 designs missed by Emitted and missed two passed by Emitted. Only one of the 78 complete length successes for Direct failed the cut check, yet 64 drawings overall failed it. Of these, 54 were new failures and one previous failure was repaired. Among the 54, 40 had spikes, 31 had self-intersections and four had degenerate edges. Counts overlap. The learned Emitted policy introduced 51 failures and repaired one. All redraws reduced both fidelity measures by more than the allowed .005. **Neither candidate advances to final projection.**

## Which seams changed?

Holding the original reference assignment fixed, no design changed its complete length status between independent targets and closed curves. This hides losses in incomplete sets. Of 7,632 initially matched stitches across 457 designs, Direct went from 6,701 hits to 6,540. It lost 181 hits across 69 designs and gained 20. The losses included 162 equalities, 11 ease and eight gathers. All 162 lost equalities had correct emitted instructions. Emitted lost 154 equalities, eight ease and ten gathers and gained 15, going from 6,580 to 6,423.

Recomputing matches on the same Direct curves removed 598 matches and added 387. Of the removed matches 372 had passed, and 175 of the added matches passed. This left 6,343 hits on 7,421 matches, only ten more hits than Raw. For Emitted the corresponding pass counts were 448 removed and 150 added, leaving 6,125 hits. On both arms every stitch that retained a match had the same outcome, even when the reference changed. The attribution concerns evaluation correspondences. The predicted seam graph stayed fixed.

Thus a higher count of fully successful designs can coexist with fewer correct stitches and a less faithful distribution of outlines. These development results isolate a failure in realizing the lengths while preserving geometry. They do not demonstrate superiority to a simple rule applied to generated geometry. A [separate diagnostic](program-closure-fallback.md) asks whether the emitted declarations themselves can screen out destructive changes.


## Reproduction

Start from the [masked length archives](program-edge-balance-results.md#reproduction) in the same single-threaded CPU environment. For each of the first three commands, run with `--first` on ranks 1–8 and then without flags on all 500. The full pass must reproduce each pilot row exactly. Run the scoring and trace commands with `--published` to verify the repository tables. The final command redraws the figure. See the [run log](../reports/daily/2026-12-18.md) for hashes.

```bash
nice -n19 "$py" -B scripts/close_program_balance.py "$Validation" "$Peers"
nice -n19 "$py" -B scripts/score_program_balance.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/trace_balance_closure.py "$Validation" "$Peers"
"$py" -B scripts/plot_balance_closure.py
```

[Scores](../reports/balance_closure_scores.csv) · [Paired differences](../reports/balance_closure_pairs.csv) · [Changes by stage](../reports/balance_closure_steps.csv) · [Decision](../reports/balance_closure_gate.csv) · [Seam losses](../reports/balance_closure_seams.csv) · [Rematching](../reports/balance_closure_map.csv)

The score table sums design IoU and stitch F1 in parts per million. Divide by 500 and by one million for the mean. Motion is the sum of each constructed design's maximum L1 vertex displacement in micrometres. The maximum column gives the largest individual displacement. Rejected inputs receive zero success credit. In the rematching table, an address change means a match was lost or gained. Replacement means a predicted stitch stayed matched but its reference pair or orientation changed. Stable matches must preserve their pass or fail status on the same returned geometry.
