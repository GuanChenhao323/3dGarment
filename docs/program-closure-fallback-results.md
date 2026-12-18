# When should a generated program keep its original drawing?

The [decision rule](program-closure-fallback.md) compares two complete drawings made from the same 8B Program output. The candidate has the same seam graph and a different outline. We use the original whenever the candidate fails cutting. The **strict** policy also requires the candidate to satisfy every emitted declaration within 3 mm, and keeps an original that already passed both tests. Rejected generations remain in the 500-design denominator. The 468 successful generations each supplied one original and five redraws. We computed the decisions from these shapes and predicted instructions, then joined them to independent checks on the identical drawings.

In the table a switch selects the candidate. Clean requires full correspondence, independent 3 mm length compliance, T2 and no cutting failure. Joint adds correct recovery and actual satisfaction of all original declarations. Movement counts use the maximum per-vertex L1 distance from the original in each design. The drawing cap was 40 mm. No final projection was used.

| Decision | Source | Switches | >10 mm | T2 | Cut failures | Clean (+/−) | Joint (+/−) | Mean IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | Raw | 0 | 0 | 83 | 11 | 58 (+0/−0) | 50 (+0/−0) | 0.67392 | 0.61730 |
| Cut only | Blind | 405 | 228 | 75 | 10 | 53 (+9/−14) | 45 (+4/−9) | 0.66630 | 0.60134 |
| Cut only | Emitted | 407 | 238 | 100 | 10 | 67 (+14/−5) | 56 (+6/−0) | 0.66492 | 0.60358 |
| Cut only | Procedure | 409 | 250 | 88 | 9 | 56 (+10/−12) | 50 (+4/−4) | 0.66522 | 0.60134 |
| Cut only | Shift | 404 | 267 | 83 | 10 | 55 (+10/−13) | 49 (+4/−5) | 0.66228 | 0.60140 |
| Cut only | Direct | 404 | 244 | 129 | 10 | 77 (+24/−5) | 68 (+18/−0) | 0.66366 | 0.60846 |
| Strict | Blind | 19 | 4 | 95 | 11 | 66 (+8/−0) | 54 (+4/−0) | 0.67373 | 0.61736 |
| Strict | Emitted | 67 | 26 | 102 | 11 | 71 (+13/−0) | 56 (+6/−0) | 0.67302 | 0.61654 |
| Strict | Procedure | 19 | 4 | 95 | 11 | 64 (+6/−0) | 54 (+4/−0) | 0.67379 | 0.61736 |
| Strict | Shift | 27 | 8 | 97 | 11 | 66 (+8/−0) | 54 (+4/−0) | 0.67380 | 0.61663 |
| Strict | Direct | 153 | 84 | 130 | 10 | 82 (+24/−0) | 68 (+18/−0) | 0.67122 | 0.61485 |

The strict Direct policy preserved all 58 clean originals and added 24. Its mean IoU and F1 declined by .00270 and .00244 relative to Raw. Rejecting cut failures alone retained the original five losses and reduced both fidelity scores by more than .005. Strict selection also reduced the count of Direct drawings moving over 10 mm from 307 without selection to 84. It still used the larger drawing allowance. The clean gain does not exclude regressions on individual tests. Direct gained 49 T2 passes and lost two.

**The selection rule protects one outcome by construction.** A joint success already passes cutting and its own instructions, so strict selection always keeps it. Zero joint losses provide no independent evidence. A clean success can violate an emitted instruction. Keeping every clean success was therefore an empirical result. The clean count rose by 24 on 153 switches, leaving 129 switched drawings without a new clean success.

Both candidates passed this exploratory screen. Every strict arm used the same emitted program to accept or reject candidates, and only Direct applied its ratios without regression. This leaves a confound between the source of the instructions and the formula. The [next comparison](strict-direct-sources.md) holds the formula fixed and varies the source at drawing and acceptance separately.

## Reproduction

Use the same private validation and prediction archives as in the [panel closure study](program-balance-closure-results.md#reproduction). The first two steps read only generated outputs for the decisions. Each complete pass must reproduce ranks 1–8. The last command verifies decisions against the original scoring, joins all cases again and compares the tables byte for byte.

```bash
nice -n19 "$py" -B scripts/select_closure_fallback.py "$Validation" "$Peers" --first
nice -n19 "$py" -B scripts/select_closure_fallback.py "$Validation" "$Peers"
nice -n19 "$py" -B scripts/grade_closure_fallback.py "$Peers" --first
nice -n19 "$py" -B scripts/grade_closure_fallback.py "$Peers"
nice -n19 "$py" -B scripts/grade_closure_fallback.py "$Peers" --published
```

[All comparisons](../reports/closure_fallback_scores.csv) · [Overlapping cut failures before selection](../reports/closure_fallback_cuts.csv) · [Decision](../reports/closure_fallback_gate.csv) · [Archive hashes](../reports/daily/2026-12-18.md)
