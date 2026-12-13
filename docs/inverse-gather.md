# Which errors can changing a gather ratio repair?

We used the [independent receiver experiment](receiver.md) to fix every generated action, coordinate and stitch role. The validation set consists of 500 designs, including two rejected paths. All arms use the existing 10 mm vertex budget, the same cut checks and the same independent reference transfer before and after projection. The primary question is whether the decision within a single learned distribution changes whole-pattern verification. We also ask how many failures remain if matched instructions are supplied by a privileged evaluator.

## Two decisions on the same conditional distribution

Let D denote the length of the generated donor edge in millimetres and let u = 1/r denote the intended receiver length per donor millimetre. An instruction with value v disagrees with u by D |v − u| before solving. We trained a categorical readout on the four endpoint features of the frozen projected image decoder. The input orders the two edges by the proposed direction. Training uses the declared donor. Decoding uses the original predicted donor. No reference lengths or coordinates enter the decision.

The readout has a 64-unit SiLU layer and 257 equally spaced inverse-ratio sites from 1/3 to 1/1.10. Each target divides mass between its two adjacent sites to preserve its mean. The loss is soft cross entropy plus ten times the mean squared CDF discrepancy across sites. Training uses the same order of 10,000 designs for 18 epochs and 55,096 gather examples in each epoch. Minibatches without gathers receive no update. The comparison to the earlier log-ratio regression changes the output layer and training criterion. Only the following two decisions share every weight.

* **Median** selects the lower posterior median in inverse ratio.
* **Window** maximizes the probability mass within 3 mm at the generated donor length. For each possible left atom we find the farthest right atom at most 6 mm away in receiver units. We return their midpoint for a maximum-mass run. We retain the median whenever it is optimal and use proximity to it to resolve remaining ties.

We apply these decisions at the original drawing, before the solver can change D. The window objective measures agreement with a declaration at one length. It gives no guarantee about the final contour. The two policies differed on 2,367 of 2,408 predicted gathers across 347 designs.

## Development results

[Six policies](../reports/inverse_gather_500.csv) are compared on identical drawing geometry. The [paired table](../reports/inverse_gather_paired_500.csv) includes the 111 structures absent from training. T2 checks transferred references and can pass on partial correspondence. Verification also requires complete stable correspondence, directed checks and valid cutting geometry.

| Policy | T2 | Verified | Matched errors | Fixed | Introduced | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equality | 138 | 79 | 1,473 | 2,660 | 123 | .71733 | .70915 |
| Constant 1.10 | 158 | 102 | 1,385 | 2,701 | 76 | .71786 | .70886 |
| Original program | 155 | 99 | 1,306 | 2,770 | 66 | .72029 | .70316 |
| Independent regression | 158 | 102 | 1,317 | 2,755 | 62 | .72022 | .70593 |
| Median | 159 | 102 | 1,288 | 2,779 | 57 | .72015 | .70859 |
| Window | 161 | 102 | 1,318 | 2,752 | 60 | .71928 | .70727 |

Median, window, constant and independent regression verified the same 102 designs. Both distribution decisions verified four unseen designs, none with the exact target graph. Window lost 0.00087 in mean IoU against median (95% paired design bootstrap interval −0.00152 to −0.00024). The mean F1 difference was −0.00132 (−0.00651 to 0.00384). These are exploratory, single-seed comparisons on a reused development set.

[Local comparison](../reports/inverse_gather_local_500.csv) uses 711 matched nonmodal gathers with correctly predicted side across 178 designs. Resample designs 10,000 times and retain all their eligible joins to estimate per-seam means. Median had 158 hits and window 161, versus 122 for independent regression and 16 for constant. The model assigned an average probability advantage of 6.82 percentage points to the window. The observed difference was 0.42 points (−5.48 to 6.08). The window increased mean absolute disagreement from 18.861 to 22.574 mm, a difference of 3.713 mm (2.022 to 5.406). Model probabilities are conditional on training inputs. Their use on generated contours and this selected matched subset can change calibration.

Among the 57 fully matched designs with nonmodal gathers, 21 admit all reference constraints. For either learned decision, three admit predicted and reference rules simultaneously. Replacing one correctly directed predicted gather amount with the declared value, trying each eligible seam separately, makes four additional designs feasible for median and three for window. Replacing all such amounts makes 14 feasible in each arm. An erroneous gather at a plain seam or a reversed gather keeps its policy-specific amount. Thus the all-corrected total need not be identical across policies. For example the constant gives 15. None of the six unprivileged arms verified any of these 57 designs.

## Reference interventions on the generated drawing

These [counterfactuals](../reports/declared_receiver_500.csv) use the same projected image model and independent regression proposals. They use privileged information and must stay separate from model scores. The evaluator transfers constraints by the original matching. It leaves unmatched operations intact, never adds or removes a stitch and runs the same soft solver and post-solve checks.

| Available instructions | T2 | Verified | Verified on 57 | Errors | New errors | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Predicted only | 158 | 102 | 0 | 1,317 | 62 | .72022 | .70593 |
| Correct amount on already correct donors | 174 | 109 | 7 | 1,080 | 18 | .72075 | .70520 |
| Correct gathers and equality elsewhere on matches | 185 | 114 | 12 | 978 | 0 | .72100 | .70668 |
| Complete declarations including ease on matches | 185 | 115 | 12 | 975 | 0 | .72103 | .70721 |

The [paired comparison](../reports/declared_receiver_paired_500.csv) gained seven verified designs from correct amounts, five more from correcting gather type and side, and one more from ease, with zero verification losses at each step. The full change was 2.6 percentage points (1.4 to 4.0). Correct declarations reduced the total matched seam error count by 342. Nineteen designs had a higher number of errors than under the independent policy, even though no new error was introduced relative to the unsolved drawing. The two comparisons use different baselines.

## What limits verification?

The [partition](../reports/receiver_limits_500.csv) applies the following checks in order. It is specific to the frozen inputs, matching procedure, motion family and budget. The reference feasibility test is conditional on complete initial matching. An individual feasible witness can still fail cutting checks.

| First applicable outcome | All 500 | Unseen 111 |
|---|---:|---:|
| Rejected path | 2 | 2 |
| Too few stitches | 144 | 63 |
| Too many stitches | 73 | 28 |
| Equal counts, incompatible stitched-panel multigraph | 9 | 4 |
| Compatible multigraph, incomplete geometric matching | 105 | 7 |
| Complete, reference constraints infeasible | 43 | 3 |
| Reference feasible, declared projection still fails directed tolerance | 5 | 0 |
| Directed pass, cutting failure | 3 | 0 |
| Cut pass, rematching failure | 1 | 0 |
| Verified only after receiving declarations | 13 | 0 |
| Already verified by independent predictions | 102 | 4 |

Of 105 incomplete but structurally compatible drawings, 54 have exact cyclic graphs and another 46 agree after merging consecutive unstitched edges. The remaining five only agree as stitched-panel multigraphs. Compatibility alone gives no evidence that the target silhouette was preserved. Of the 167 complete drawings, 124 allow all reference constraints within budget, 118 returned minimum-radius witnesses pass cutting and 115 pass the actual declared projection. The witness and soft projection can produce different solutions. Among the 57 nonmodal cases, 36 are blocked before projection. The nine further failures after supplying declarations all occur here.

**Decision.** Keep the median as a diagnostic for seam errors and retain the independent and constant controls. Stop adjusting the point estimate in isolation. The next experiment should test recoverability of stitch count and ordered connectivity from the same projected image decoder before any geometric intervention. Compare single-prefix output with a bounded list of complete action sequences, including alternatives that change the number of sewn edges. Separate candidate recall from actual selection, retain all failures and forbid reference information in selection. If the pool seldom contains the correct unseen graph, change the structural generator before training a selection rule.

## Reproduction

Follow [the receiver setup](receiver.md#reproduction) to define the shell arrays and archives. Keep output under the private server home directory. All commands use development data. The small training and prediction passes precede the full comparison. Only aggregate tables are versioned.

```bash
I="$Rcv/inverse"
B="$Rcv/full/draw"
G="$Rcv/full/grade"
for split in small full; do
  flags=()
  if [[ "$split" == small ]]; then flags=(--small); fi
  d="$I/$split"
  "${py[@]}" scripts/train_inverse_gather.py "${args[@]}" "$d/fit" "${flags[@]}"
  for flag in --first ""; do
    if [[ "$split" == small && -z "$flag" ]]; then continue; fi
    "${py[@]}" scripts/predict_inverse_gather.py "${args[@]}" "$Q/full/decode/blind" "$Rcv/full/fit" "$B" "$d/fit" "$d/pred" $flag
    "${py[@]}" scripts/grade_inverse_gather.py "$PAIR" "$REF" "$B" "$G" "$d/pred" "$d/grade" $flag
  done
done
"${py[@]}" scripts/compare_inverse_gather.py "$B" "$G" "$I/full/pred" "$I/local"
for flag in --first ""; do
  "${py[@]}" scripts/replay_declared_receiver.py "$PAIR" "$REF" "$B" "$G" "$I/replay" $flag
done
"${py[@]}" scripts/audit_receiver_limits.py "$PAIR" "$REF" "$B" "$I/replay" "$I/limits"
```

The two scoring commands can use up to four low-priority CPU workers on records provided by the parent. No worker scans the shared dataset. In paired tables estimates scale by one million, including per-design counts of failures and repairs. In the local table distances use micrometres and rates use parts per million.

## Follow-up on missing stitches

The [prefix search experiment](prefix-beam.md) varies generated stitch counts, order and free boundaries before drawing. It measures how often a correct structure is available, how often a blind decision selects it and whether that decision survives independent verification.
