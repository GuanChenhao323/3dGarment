# Did the drawing carry the right instructions?

The [structural comparison](structural-closure.md) measured whether the solved draft satisfied independent sewing requirements. That test can accept equal lengths for an ease seam. The drafting program, however, permits a specified amount of additional fabric on one specific side. We therefore read the instructions themselves before inspecting the solved geometry.

## Reapplying an instruction to the same receiver

For each matched stitch the [audit](../scripts/score_rule_recovery.py) checks its type, then the directed donor when applicable. An independent reference fixes receiver length R in mm. Under a true gather ratio t and proposed ratio p, the proposal requests pR of fabric. Applying the true gather to that material gives pR/t. We count a hit if the direction is correct and the absolute discrepancy R |p/t − 1| is at most 3 mm. For ease we analogously compare the two upper endpoints of the allowable intervals using 1+p and 1+t. A plain seam needs the correct type. We also report exact parameter agreement within 10⁻⁶, a 1 mm threshold and a 20% longer receiver at 3 mm. The longer receiver is a sensitivity calculation. It does not deform a panel or test whole-garment editing.

The receiver length enters scoring only. Each pair can match one reference at most. Missing and unmatched stitches never earn a hit. **Full rule recovery** requires a complete nonempty bijection and a hit on every stitch. **Joint success** additionally requires the original geometric verification, including independent rematching and cut checks. These are exploratory secondary outcomes. The planned T2 endpoint is unchanged.

## How much can measurements explain?

On the [500 exact validation targets](../reports/target_instructions.csv), the [geometric rule](../scripts/compare_visible_repairs.py) proposes equality within 1 mm, ease up to a measured ratio of 1.10, and a gather above it. The longer side supplies fabric. The amount is rounded to three decimals. This diagnostic uses exact input geometry, with no per-design declarations supplied to the rule.

| Instruction source on the same target drawing | Type hits | Correct side and type | Also within 3 mm | Full rule recovery / 500 |
|---|---:|---:|---:|---:|
| Equality | 10,585 | 10,585 | 10,585 | 67 |
| Edge lengths | 13,179 | 13,133 | 12,971 | 172 |
| Embedded reference | 14,266 | 14,266 | 14,266 | 500 |

Edge lengths recover 2,296 of 2,592 gathers and 928 of 1,089 ease requests within tolerance. Of the 1,295 incorrect instructions, 1,087 have the wrong type, 46 more have reversed sides and 162 miss the amount. This specific heuristic leaves substantial information unrecovered. These observations do not prove that every estimator using geometry must fail. The embedded row is a positive control for the evaluator. The [original 8B pilot](../reports/pilot_instructions.csv) matched only two plain seams in the geometry arm and one plain seam in the program arm, giving no comparison on directed instructions.

## What survives free generation?

We retain all 500 development images and 15 failed generations from the free vector study. All variants produce the same 13,078 addresses. Prior's initial correspondence fixes 8,983 matched stitches for the first comparison. Of 2,592 true gathers, 1,104 have an address match. Thus 1,488 are already lost to generation or correspondence before any decision about type, direction or amount. Counts below include all 1,104.

| Reader | Gather type | Also correct donor | Also within 3 mm | Within 3 mm for 1.2R |
|---|---:|---:|---:|---:|
| Threshold on unclosed lengths | 875 | 830 | 87 | 75 |
| Measured training labels | 886 | 858 | 232 | 212 |
| Coupled training labels | 891 | 872 | 245 | 224 |
| Training layout with local fallback | 527 | 482 | 138 | 134 |
| Local context | 504 | 435 | 137 | 131 |
| Separate with fixed ratio 1.1 | 892 | 874 | 136 | 133 |
| Separate | 892 | 874 | 252 | 232 |

The matched training-label comparison is [Coupled against Measured](signed-feed.md). It adds 13 gather hits, a mean of .026 per design with a paired 95% interval of −.012 to .064. Separate gains 114 over the layout lookup (.228 per design, .142 to .324). Replacing 1.1 with learned amounts on Separate's own donors adds 116 (.232 per design, .148 to .328). The latter comparisons change more than the supervision source or intervene on the predicted amount. We bootstrap whole development designs 10,000 times with seed 1212. Intervals condition on one trained fit. See the [counts](../reports/rule_recovery.csv) and [paired differences](../reports/rule_recovery_pairs.csv).

On each method's **own** initial correspondence, Separate verifies 111 garments but recovers all instructions on only 54 of them. Backoff verifies 108 and also recovers 54. One design moves in each direction between their joint success sets. Each has two joint successes on 111 training-unseen target graphs and one that also reproduces the exact graph. We have no evidence of a whole-design advantage over this lookup.

[Breaking down verified cases](../reports/verified_rule_errors.csv) identifies a systematic limitation. All 57 discrepancies for Separate come from 246 ease requests. The model handles every non-gather as equality. The 50 gather and 1,630 plain instructions in those 111 verified designs all pass the rule check. Equality can satisfy a particular realization of ease, yet discards its allowance and donor. This motivates predicting ease separately on the remaining addresses.

## Reproduction

Use the [structural closure](structural-closure.md#reproduction) paths. Set Recover to a fresh directory in the server home. Only the grading commands take reference files. Keep individual records on the server.

```bash
set -euo pipefail
roots=("$H/grade" "$F/draw" "$F/grade" "$C/draw" "$C/grade" "$G/grade" "$G/draw")
run_both scripts/score_rule_recovery.py "$PAIR" "$REF" "${roots[@]}" "$Recover"
cmp reports/rule_recovery.csv "$Recover/all/recovery.csv"
cmp reports/rule_recovery_pairs.csv "$Recover/all/differences.csv"
"${py[@]}" scripts/verified_rule_errors.py "$Recover" | cmp reports/verified_rule_errors.csv -
```

Use [paired validation](paired-validation.md#reproduction) for Large, Replay, Trial and PY. Choose a fresh home directory for AuditRules. Run development mode with the fully graded 500-image Validation directory only after both models complete.

```bash
audit=("$PY" -B scripts/audit_paired_instructions.py "$Large" "$REF")
"${audit[@]}" "$Replay" "$AuditRules/target" target --first
"${audit[@]}" "$Replay" "$AuditRules/target" target
"${audit[@]}" "$Trial" "$AuditRules/pilot" pilot --first
cmp reports/target_instructions.csv "$AuditRules/target/all/summary.csv"
cmp reports/pilot_instructions.csv "$AuditRules/pilot/first/summary.csv"
```
