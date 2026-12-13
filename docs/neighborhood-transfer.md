# Can local sewing rules transfer between different contour graphs?

The [alteration test](alteration-decisions.md) found all 74 additional cautious approvals on exact matches of a generated action sequence to training. We asked whether a rule reader can transfer across whole drawings. We held the image-conditioned contour generator fixed and excluded training observations from the same graph during rule readout. This intervention leaves the upstream model and its training exposure unchanged. It cannot establish end-to-end generalization to new styles or designs outside a component library.

## Structural exclusion

The [reader](../scripts/read_seam_neighborhoods.py) processes 10,000 training designs and 500 frozen image generations. For each generated action stream, we remove every rule observation from a training garment with the same [cyclic contour graph](../scripts/stitch_topology.py) after merging consecutive free edges. The key ignores panel names, panel order, contour origins, geometry and curve types. It preserves cyclic traversal direction, stitches and their flip flags. Only the generated graph is available to the exclusion procedure. A different graph can still contain identical components or local motifs.

* Ordered represents both panels by cyclic sewn/free masks starting at the seam, along with flip, same-panel status and whether the stitches continue onto the neighbors. It places the opening endpoint first.
* Symmetric chooses a canonical order of the two endpoint descriptions and transfers the donor back to the original order. When both descriptions are identical it emits equality.
* Neighbor adds the cyclic masks reached by crossing the preceding and following edges on either panel, including flip and return links to the two focal panels. It uses at least five remaining examples for the detailed key and otherwise falls back to Symmetric.

All three vote over five roles, covering equality, either ease donor and either gather donor. They predict the conditional median in log space. In contrast to the [earlier ease-only readout](ease-completion.md), the new readers also have to identify and quantify gathers. We compare procedural labels, measurements on training drawings, and measured labels with a 4% minimum for ease. The 4% setting came from earlier development comparisons.

## Complete instructions

The [scorer](../scripts/score_seam_neighborhoods.py) keeps Separate's independent pre-solve correspondence fixed. A correct instruction matches the reference type and donor, with a boundary error of at most 3 mm on the reference receiver. Exact role recovery requires complete matching with every type and direction correct, ignoring the amount. A fully correct design also meets the amount criterion at every address. A failure to generate or match remains in the denominator. This test measures the predicted instructions before their execution.

Of 14,266 reference stitches, 9,015 were matched. Of 500 designs, 15 were rejected and 183 had complete nonempty correspondence. All 183 had a generated graph present in training under the collapsed key. None of the 54 generations with an unseen collapsed graph had complete original edge correspondence. The 111 unseen target graphs use the original, finer graph definition. They include four complete matches and two fully correct designs under excluded Neighbor.

| Reader | Training labels | Same graphs available | Correct instructions | All roles correct | All instructions correct |
|---|---|---|---:|---:|---:|
| Neighbor | Program | Yes | 7,431 | 89 | 70 |
| Ordered | Program | No | 7,231 | 38 | 36 |
| Symmetric | Program | No | 7,247 | 38 | 36 |
| Neighbor | Program | No | 7,286 | 44 | 36 |
| Neighbor | Measured | No | 6,836 | 28 | 21 |
| Neighbor | Measured at 4% | No | 7,055 | 31 | 25 |

The [paired results](../reports/neighborhood_changes.csv) show exactly the same 36 full successes for all three excluded program readers. Neighbor recovered 55 more individual instructions than Ordered. Comparing excluded Neighbor with its 4% measured counterpart gives 12 design gains and one loss. Allowing the same graph back into Neighbor gives 35 gains and one loss. See [all partitions](../reports/neighborhood_instructions.csv). Intervals resample whole development designs 10,000 times with seed 1212 and condition on a single upstream fit.

## Where the 1,729 errors originate

The [privileged diagnostic](../scripts/audit_neighborhood_errors.py) examines the exact post-exclusion pool chosen at each matched address. It first checks the archived prediction. A mismatch receives one mutually exclusive explanation, in order of availability.

| Reason | Errors |
|---|---:|
| Local sides tied | 64 |
| No training observation after exclusion | 159 |
| Required type absent | 160 |
| Required side absent | 54 |
| Required role present, no usable amount or median | 221 |
| Acceptable observed amount, incorrect conditional median | 611 |
| Correct role's median would pass, another role selected | 460 |

Of the 611 median errors, 566 concern gathering. On the 183 complete drawings, choosing the correct role wherever its median passes could raise 36 successes to 51. Also choosing an acceptable training observation when one exists could raise this to 63. These [diagnostic counts](../reports/neighborhood_errors.csv) retain already correct defaults and are specific to the chosen pool. They use reference information unavailable to the predictor. Per-kind full counts allow an absent kind on a complete drawing.

## Does a coarse length ratio resolve these errors?

[Wang et al.](https://arxiv.org/html/2607.21213v1) combine local geometry with graph context to estimate seam correspondence. [SewFusion](https://arxiv.org/abs/2609.23548) separates discrete topology from panel geometry. Here we keep the generated pairs fixed and ask whether their estimated lengths help recover an instruction.

The [weighted reader](../scripts/condition_rule_amount.py) uses the two independent Free vectors before closure or seam projection. It maps lengths a and b in canonical side order to the signed log ratio x, flooring lengths at 0.1 mm and setting x to zero for differences within 1 mm. For each training example in the excluded Neighbor pool, its measured log ratio z receives weight exp(−(x−z)² / (2 log²(1.1))). The scale comes from the existing geometric gather threshold. We either keep the role vote and take the weighted median amount or weight both decisions. All three label sources use the same measured training ratios as evidence. The [scorer](../scripts/score_conditioned_rules.py) verifies that the unweighted branch reproduces earlier counts.

| Observation | Weighted decisions | Fixed | Newly wrong | Correct | Fully correct designs |
|---|---|---:|---:|---:|---:|
| None | Neither | 0 | 0 | 7,286 | 36 |
| Predicted | Amount | 29 | 43 | 7,272 | 36 |
| Predicted | Role and amount | 181 | 125 | 7,342 | 34 |
| Reference, diagnostic | Amount | 142 | 6 | 7,422 | 36 |
| Reference, diagnostic | Role and amount | 568 | 7 | 7,847 | 42 |

All rows use procedural training labels. See the [three sources](../reports/neighborhood_weighted.csv) and [design-paired differences](../reports/neighborhood_weighted_pairs.csv). The predicted joint decision gained 56 individual instructions, but lost two previously correct drawings and gained none. It failed the [registered criterion](../reports/daily/2026-12-14.md) for advancing to the shared solver.

The [diagnostic substitution](../scripts/diagnose_ratio_observations.py) changes only the length observation on matched addresses to the exact corresponding reference edge lengths. It leaves candidate pools, addresses, unmatched outputs and weights' functional form unchanged. Among the 611 median errors, predicted joint weighting corrected 54 and reference weighting corrected 301. Across 1,096 matched gathers the two approaches recovered 169 and 470 instructions, respectively. The [repair table](../reports/neighborhood_length_diagnostic.csv) repeats the whole-design full count on each error stratum. It is not a per-stratum full count. The diagnostic confirms sensitivity to length quality. Even reference measurements can leave an ease cap undetermined or a needed rule absent from the pool.

## Replay

Continue from [ease completion](ease-completion.md) with a new private directory X in the server home. Keep the two privileged diagnostic directories separate from predictions. The scripts run eight cases first, then all 500. Both phases use the same training partition. No test examples enter any of these commands.

```bash
set -euo pipefail
base=("${roots[@]}" "$EaseRun/blind" "$X/read")
run_both scripts/read_seam_neighborhoods.py "${args[1]}" "$P" "$L/blind" "$X/read"
run_both scripts/score_seam_neighborhoods.py "$PAIR" "$REF" "${base[@]}" "$X/grade"
run_both scripts/audit_neighborhood_errors.py "${args[1]}" "$P" "$PAIR" "$REF" "${base[@]}" "$X/grade" "$X/reasons"
run_both scripts/condition_rule_amount.py "${args[1]}" "$P" "$H/draw" "$G/draw" "$X/read" "$X/weighted"
extended=("${base[@]}" "$X/grade" "$X/weighted")
run_both scripts/score_conditioned_rules.py "$PAIR" "$REF" "${extended[@]}" "$X/weighted_grade"
run_both scripts/diagnose_ratio_observations.py "${args[1]}" "$PAIR" "$REF" "${extended[@]}" "$X/weighted_grade" "$X/reasons" "$P" "$H/draw" "$X/diagnostic"
cmp reports/neighborhood_instructions.csv "$X/grade/all/instructions.csv"
cmp reports/neighborhood_changes.csv "$X/grade/all/changes.csv"
cmp reports/neighborhood_errors.csv "$X/reasons/all/errors.csv"
cmp reports/neighborhood_weighted.csv "$X/weighted_grade/all/weighted.csv"
cmp reports/neighborhood_weighted_pairs.csv "$X/weighted_grade/all/contrasts.csv"
cmp reports/neighborhood_length_diagnostic.csv "$X/diagnostic/all/diagnostic.csv"
```
