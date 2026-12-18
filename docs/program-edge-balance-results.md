# What numerical information does a generated seam carry?

The [masked prediction study](program-edge-balance.md) asks whether the 8B Program output helps divide length between two edges at a given scale. The generator already produced contours. We preserve their geometric mean length, the generated addresses and the flip. The regression sees no individual length at prediction time. The generated instruction itself may reflect the contours. This test cannot establish that an image alone carries the information.

For a pair with lengths A and B, we fit the log ratio on the geometric mean M, with or without the type, direction and amount of the drafting operation. The two regressions use identical training rows and the same address groups. Predicted log ratio z yields lengths M exp(z/2) and M exp(−z/2). The fit used 301,662 training stitches from 10,000 programs with 2,569 retained groups including backoffs. For 148 training stitches we floored a length at 0.1 mm in the logarithm. No development stitch needed this. Predictions included 12,452 stitches, of which 7,632 had an initial independent match. All 500 designs count, including 32 rejected generations. Complete length recovery requires a nonempty bijection to every reference stitch and directed residuals at most 3 mm.

## Fixed scale with a learned ratio

| Input to length prediction | Whole sets | Hits / 7,632 | Excluded in relaxed check | Mean error per edge (mm) |
|---|---:|---:|---:|---:|
| Raw curves | 58 | 6,333 | 349 | 25.889 |
| Blind | 54 | 6,331 | 302 | 25.911 |
| Emitted | 67 | 6,580 | 316 | 26.117 |
| Procedure | 56 | 6,470 | 442 | 26.666 |
| Shift | 55 | 6,428 | 460 | 26.904 |
| Direct, no fit | 76 | 6,701 | 303 | 26.483 |

Blind omits the four rule features. Emitted, Procedure and Shift use the same fitted coefficients with the generator's rule, a training-only address lookup and another prediction at that address respectively. Shift rotates the source among generated designs. Of 7,632 matches, 7,467 had another source available and 948 had different fitted output lengths. Emitted gained 12 whole sets relative to Shift and lost none. The relaxed check allows each proposed edge length to change independently by up to 20 mm. Counts are exclusions under that hypothetical interval, without simultaneous closure or vertex constraints.

**The net gain of 249 hits over Blind came entirely from equalities.** Emitted gained 249 equality hits and 26 gather hits and lost 26 ease hits. Restricting to gathers with a declared multiplier different from 1.1, it passed 69 of 675 versus 43 for Blind. Among the 6,557 initially correct instructions, conditioning gained 306 hits. The 626 wrong types or donor sides cost 41 hits and the 449 wrong amounts cost 16 more. These splits use independent declarations for analysis only. Emitted had higher length error than Raw and more excluded stitches than Blind. The [decision rule](../reports/edge_balance_gate.csv) triggered construction of closed panels with Direct included.

## Holding the formula fixed

Direct sets the length ratio to the declared multiplier, the maximum allowed ease factor or one. In a [follow-up](direct-balance-controls.md) we applied that same formula to each instruction source. The two checks measure different properties. Length recovery evaluates whether the constructed lengths honor the independent declaration. Request recovery also requires the predicted type, donor and numerical boundary on the reference receiver. Neither is a check of physical assembly.

| Instructions used | Length sets | Request sets | Both | Length alone |
|---|---:|---:|---:|---:|
| Equality everywhere | 67 | 32 | 32 | 35 |
| Procedure | 67 | 64 | 64 | 3 |
| Emitted | 76 | 67 | 67 | 9 |
| Shift | 63 | 58 | 58 | 5 |
| Prior | 73 | 71 | 71 | 2 |
| Hybrid | 71 | 67 | 67 | 4 |
| Emitted, draw zero ease | 86 | 67 | 67 | 19 |

For Hybrid the Procedure type and donor agreed on 865 matched numerical requests and its amount replaced 755 different values. Hybrid and Emitted each recovered 67 complete sets of requests, with three unique to each. With identical length construction, Emitted gained seven cases meeting both conditions over Procedure and lost four. The corresponding difference against Prior was zero gains and four losses. The comparison is exploratory and highly sensitive to the endpoint.

An equality fits every permissible ease interval. Drawing zero excess on predicted ease stitches raised whole length recovery from 76 to 86, with eleven gains and one loss. It preserved the original declarations. The nine cases passing lengths alone became nineteen. In a more extreme control, forcing equality everywhere satisfied all 468 reference ease lengths but recovered none of their instructions. These results motivate checking whether preserving ease permissions changes [edit decisions on fixed parents](program-ease-edits.md).

The [closed drawing study](program-balance-closure.md) separately tests the six original length policies. These independent predictions cannot by themselves show a gain in T2 or verification.

## Reproduction

Start from the sealed [8B outputs](paired8-results.md#reproduction), [peer analysis](paired-program-peer-results.md#reproduction-and-tables) and [Prior projections](program-number-results.md#reproduction). Use the same private directories and single-threaded CPU environment. Run each command first with `--first`, then without it before going to the next command. The training pilot has 128 rows. Development pilots use the first eight recipients with the full rotation pool. Both grade commands accept `--published` to reproduce the public tables from the sealed rows. See the [daily log](../reports/daily/2026-12-18.md) for hashes.

```bash
nice -n19 "$py" -B scripts/fit_edge_balance.py "$Data" "$Peers"
nice -n19 "$py" -B scripts/predict_edge_balance.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/grade_edge_balance.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/direct_balance_controls.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/grade_direct_balance.py "$Validation" "$Peers"
```

[Length scores](../reports/edge_balance_scores.csv) · [Seam splits](../reports/edge_balance_details.csv) · [Paired changes](../reports/edge_balance_pairs.csv) · [Direct scores](../reports/direct_balance_scores.csv) · [Direct seams](../reports/direct_balance_seams.csv) · [Direct pairs](../reports/direct_balance_pairs.csv)

All error columns ending in `_um` give micrometres. Comparisons count gains and losses of Emitted versus the named control. The columns describing rotation and compatible numerical substitutions count eligible or changed inputs across the common observations. They are not counts of newly correct seams.
