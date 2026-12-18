# When can a better seam instruction fix a drawing?

In the [8B development comparison](paired8-results.md), the Program model generated its own panels, stitches and rules for each of 500 inputs. It rejected 32, matched every stitch on 126, recovered all types and donor directions on 96, and recovered every numerical request on 67. Joint success also requires passing independent geometric verification and satisfying the predicted program after projection. The original model achieved 64 joint successes. The following experiments reuse these outputs. None evaluates a new generator or changes the reserved test.

![Partition of numerical misses after substituting declarations](../paper/amount_obstacles.svg)

## Separating prediction from execution

We [enumerated proposals](program-number-support.md) before scoring. Of the 96 designs with correct roles, a privileged selector choosing each seam separately could recover 73 complete sets from the emission, a length measurement, two compatible training lookups and the gather minimum. Adding any same-type emission elsewhere on the drawing covered 75. Adding corresponding offers from other generated drawings with identical named stitch graphs still covered 75. Nearest legal values to the reference on grids with one, two and three decimal places covered 52, 96 and 96. This establishes adequate representational precision on these 96 designs. It gives no inference procedure for finding the right digits.

We substituted exact declarations on the same predicted geometry with the same 10 mm per-vertex L1 budget. Of the 29 numerical misses, ten passed jointly. The remaining 19 partition by first obstacle.

| First obstacle | Designs |
|---|---:|
| An independent-edge bound rules out a declared seam | 14 |
| Residual remained after the solve without that certificate | 1 |
| Cutting check | 0 |
| T2 check | 3 |
| Correspondence after projection | 1 |

Of the 14, twelve had a blocked seam whose amount was also incorrectly predicted. Among all 34 blocked seams, 31 were gathers. Relative to the declaration, 19 donors were short and 12 were long. The others were one ease and two equal seams. All 34 passed on the encoded reference geometry. Six of the 14 designs had a blocked seam with a different predicted address. Ten had at least one blocked seam at the same address. These groups overlap. At diagnostic budgets of 20 and 40 mm, the bound still excluded six and three designs. No larger-budget solve was scored. The bound relaxes shared endpoints while keeping controls fixed and arc endpoints pinned. Passing it leaves simultaneous feasibility open.

Across the original 67 complete hits the exact intervention gave 63 joint successes versus the original 64. Instruction recovery tolerates 3 mm of error at the reference receiver. Even a small change can affect the geometric checks. Over all 96, exact declarations yielded 73 joint successes, a net increase of nine.

## Does the model have useful alternatives?

On the ten newly solvable cases, local offers covered four designs. We [indexed 10,000 training programs](program-training-numbers.md) with 301,662 stitches, including 77,669 directed numerical requests. Adding the five most frequent distinct amounts at the same directed address, type, flip and edge counts raised coverage to six. All observed values with this key reached nine. Removing all conditions except type gave ten. These results include local offers and assume access to the answer for selection.

The [continuous predictor](reachable-amount-decoder.md) uses training counts to maximize the mass of acceptable amount intervals. It estimates tolerance widths from the generated receiver. Prior uses all observations at its chosen specificity. Reach discards amounts whose best possible directed residual on the generated drawing exceeds 3.000001 mm. Shift borrows both edge-length ranges from the next generated design with the same directed key, cyclically. When no other design exists it uses its own ranges. Of 2,897 predicted numerical stitches, 2,288 could be shifted across designs. The repeat subset contains 359 designs with at least one such stitch.

| Prediction | Correct among 7,632 matches | Complete sets / 500 | Gained / lost vs original | Predicted amounts outside bound / 2,897 |
|---|---:|---:|---:|---:|
| Original | 6,557 | 67 | 0 / 0 | 1,254 |
| Prior | 6,587 | 71 | 4 / 0 | 1,272 |
| Reach | 6,588 | 70 | 4 / 1 | 603 |
| Shift | 6,578 | 70 | 4 / 1 | 1,021 |

The last column uses each recipient's own geometry, including unmatched seams. Reach greatly reduced clearly infeasible requests. It failed the specified whole-set comparison against both Prior and Shift. It retained the emission on 589 seams with empty filtered support. We did not execute Reach.

## What the filter removed

On 797 matched numerical stitches with the correct type and donor, 765 had an individually acceptable value in their selected training distribution. Filtering removed all such values on 156, including 148 gathers. The exact declaration was outside the relaxed geometric bound on 184 stitches. On 173 of these even the entire interval accepted by the instruction metric was disjoint from the optimistic feasible range. The difference of eleven matters because instruction scoring allows some error.

Reach gained six stitch hits relative to Prior and lost five. All five losses involved a Prior value that already violated the geometric bound. Four had disjoint intervals. The single lost whole design contained two ease instructions. One had disjoint intervals and no remaining individually accurate training value. Its original drawing also failed independent verification. These are distinct questions. The predictor can be correct about what the design requires even when the generated drawing cannot implement it.

## Do the four new sets survive execution?

We chose Prior for an [exploratory projection](amount-prior-execution.md) after observing its instruction score. No additional reference information went to the solver. Its four new complete predictions satisfied their own programs after projection. **None of the four passed independent verification.** Two had previously passed that geometric check with different, inaccurate instructions.

| Metric on all 500 | Original | Prior | Gained | Lost |
|---|---:|---:|---:|---:|
| Complete instruction sets | 67 | 71 | 4 | 0 |
| T2 | 108 | 105 | 1 | 4 |
| Independent verification | 76 | 72 | 0 | 4 |
| Joint success | 64 | 62 | 0 | 2 |
| Cutting failures | 38 | 32 | 1 | 7 |
| Mean panel IoU | .67116 | .67137 | | |
| Mean stitch F1 | .61048 | .60874 | | |

Prior failed its retention rule. The study offers no evidence that a better marginal amount predictor alone improves execution. The gaps between any two rows are descriptive for this development set.

## What changed during projection?

The [crossed comparison](../reports/prior_cross.csv) reuses both returned geometries without any further movement. For each pairing we require an independent geometric pass, all requests correct on the original correspondence, and the returned geometry actually satisfying every reported request. All 500 inputs count. Only the diagonal entries execute the reported requests.

| Geometry solved with | Report original | Report Prior |
|---|---:|---:|
| Original | 64 | 66 |
| Prior | 62 | 62 |

The off-diagonal 66 holds the original geometry fixed and thus provides no evidence of improved construction. Across all 500 inputs only 130 original projections met every Prior request, compared with 156 meeting their original requests. This distinction matters even though the joint count rose by two.

We [decomposed residuals](../reports/prior_residuals.csv) on the four new complete sets and the two lost joint successes. All six complied with their own Prior requests and [retained their matches](../reports/prior_outcomes.csv). Four designs had nine directed failures on the reference mapping, eight ease and one gather. For projected donor D and receiver B, write v and u for predicted and reference inverse factors, using 1/(1 + allowance) for ease. The signed upper discrepancy is

    D u − B = (D v − B) + D (u − v).

Gather uses the absolute discrepancy. Ease additionally checks B − D and clips below at zero. On eight of the nine breaches, the two signed terms reinforced one another while each had magnitude at most 3 mm. Seven breaches had absolute first term at least 2.9 mm. This extends the earlier [gather diagnostic](seam-trade.md) to the 8B drawings and one-sided ease.

Two of the four new sets had no directed breach. Both failed the separate T2 ease check. The [checker](../sewable/check/t2_seams.py) also considers the measured ease ratio when the excess exceeds 1 mm. A 3 mm directed check alone cannot replace it. Replaying T2 across the six transitions gave four ease failures, one gather failure and one T2 pass with a directed breach. The [replay script](../scripts/replay_prior_checks.py) prints only aggregate check categories. No thresholds changed.

## Implications for design

The generated contours impose two different limitations. Some cannot express an acceptable request within the motion budget. Others are close enough to be vulnerable to small signed errors from projecting against a predicted boundary. A useful next comparison would condition the initial geometry on the predicted instruction and compare it with an equally trained geometry predictor on the same generated topology. It should measure the exclusion count before projection and verification after projection, with a control for the effect of simply tightening residual targets. [SewFusion](https://arxiv.org/html/2609.23548v1) trains panel geometry with exposure to generated topologies. This suggests a way to control the training context. [Suzuki et al.](https://arxiv.org/html/2612.24894v1#S6) describe alignment problems after matching panel heights. We should retain measurements of the joined curves before and after any adjustment. Neither observation establishes that the proposed conditioning would succeed.

## Reproduction

Use the [peer archive](paired-program-peer-results.md#reproduction-and-tables) and the original [8B experiment](paired8-results.md#reproduction). Data is the paired 8B training directory beside Validation, and Exchange is the sealed reference substitution archive from `exchange_generated_instructions.py`. Work in the same single-threaded CPU environment. Run each experiment first with `--first` appended and then without it, in order. Run the final T2 replay and plotting commands once each. The training inventory pilot uses 128 programs. Other pilots cover development ranks 1–8 and must agree with the 500-design pass. Rerun the second, fourth, sixth and eighth commands, plus the ninth and tenth commands, with `--published` to verify the archived rows against the repository tables. See the [run record](../reports/daily/2026-12-18.md) for manifest hashes.

```bash
nice -n19 "$py" -B scripts/program_number_sources.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/grade_program_numbers.py "$Validation" "$Peers" "$Exchange"
nice -n19 "$py" -B scripts/fit_program_numbers.py "$Data" "$Peers"
nice -n19 "$py" -B scripts/check_program_number_fit.py "$Validation" "$Refs" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/reachable_amount_decoder.py "$Validation" "$Peers"
nice -n19 "$py" -B scripts/grade_reachable_amounts.py "$Validation" "$Refs" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/execute_amount_prior.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/audit_amount_prior.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/trace_prior_residuals.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/cross_prior_execution.py "$Validation" "$Draw" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/replay_prior_checks.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
"$py" -B scripts/plot_amount_obstacles.py
```

[Proposal coverage](../reports/number_support.csv) · [Seam coverage](../reports/number_support_seams.csv) · [Training support](../reports/program_training_numbers.csv) · [Blocked seams](../reports/program_blocked_seams.csv) · [Amount scores](../reports/reachable_amount_scores.csv) · [Filter audit](../reports/amount_filter_audit.csv) · [Execution](../reports/prior_execution.csv) · [Paired changes](../reports/prior_execution_pairs.csv)

The support tables count complete numerical sets only where all roles were correct. In the execution table IoU and F1 are sums of per-design parts per million. Divide by the group size and one million for a mean. In paired changes, gain and loss count transitions from zero to one and one to zero. For cutting failures a gain means a new failure. All subsets except the full 500 are descriptive.
