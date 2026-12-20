# The learned selector recovered six orders and displaced four

[Protocol](heldout-choice.md) · [Reproduction](heldout-choice-replay.md) · [Training support](../reports/choicefit_train.csv) · [Choices](../reports/choicefit_counts.csv) · [Paired changes](../reports/choicefit_pairs.csv) · [Transitions](../reports/choicefit_moves.csv) · [Decision](../reports/choicefit_gate.csv)

## Training on predictions from a separate model

We fitted a separate planner on the first 8,000 training images. It generated four distinct feasible proposals for each of the other 2,000 training images, with no rejected images or short lists. We sealed all 8,000 proposals before scoring. The first, second, third and fourth positions had 1,178, 106, 53 and 51 correct signed orders. Multiple positions could pass on the same image. Exactly 1,343 images had both a passing and a failing candidate. The four fitted selectors learned from these lists. Another 655 images offered no correct proposal and two offered only correct proposals. We kept both groups in the report.

The study used one CPU thread and frozen image features. The extra 18-epoch planner fit took approximately 40 seconds. Its candidate search took 70 minutes 50 seconds including a replay of the first 16 lists. The four selector fits, input checks and label pass together took 13.34 seconds, with an independent fit replay taking 13.14 seconds. Selecting on all 500 archived development lists took 4.48 seconds including model loading and recomputing planner features. This excludes the original 10,000-image development planner's fit and search. The additional training cost limits direct compute comparisons.

## One decision per development image

We evaluated a single index chosen from the original four proposals for each image. All methods received the same generated lists. They kept the same training-vote operation and amount at every proposed address. The signed-order test preserves cyclic order of stitched edges and flips, ignoring free edges. The full program adds the operation, direction and the 3 mm numerical check. It does not score continuous coordinates or assembly.

| Selector | Changed / 500 | Signed order | Exact discrete contour | All types | All donors | Full program | Order / 111 unseen | Order / 42 new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint, always first | 0 | 301 | 177 | 166 | 158 | 100 | 29 | 4 |
| Procedure, seam tolerance | 26 | 306 | 181 | 170 | 162 | 102 | 30 | 4 |
| Size | 8 | 299 | 174 | 163 | 155 | 100 | 29 | 4 |
| Cost | 0 | 301 | 177 | 166 | 158 | 100 | 29 | 4 |
| Full, learned selector | 29 | 303 | 178 | 169 | 161 | 101 | 29 | 4 |
| Shuffle, permuted training targets | 365 | 112 | 74 | 55 | 53 | 32 | 9 | 2 |

Against Joint the signed-order difference was +0.40 percentage points (95% interval −0.82 to +1.68, resampling 325 contour groups). Against Procedure it gained four orders and lost seven, −0.60 points [−1.94, +0.66]. The Full selector beat all three fitted controls on observed order totals, but missed the five-order improvement over Joint and fell one complete program short of Procedure. The permuted-label control often chose rank four. Its poor performance alone cannot support a positive claim.

## What happened on the 29 switches?

Full selected ranks two, three and four on 21, seven and one images. Of these switches, six fixed a wrong order, four displaced a correct one and 19 left the order verdict unchanged. Only one of the six gains recovered a complete program. None of the four losses had a correct original program. **All 43 remaining recoverable order errors kept rank one.** None switched to the wrong alternative. Thus the missing promotions were concentrated in decisions to keep the initial proposal.

On unseen contours the two order gains and two losses canceled. On the 42 new panel graphs there were seven switches but no change in any order verdict. All four opportunities to gain an order on new graphs remained at rank one. Even with a reference-assisted choice there were only [six possible additional complete programs](../reports/mass_counts.csv) across 500 and zero among the 111 unseen contours. Changing this index alone cannot solve unfamiliar program recovery with the current candidate list and instruction vote.

We stop before drawing under the original rule. The 500 images are a development cohort repeatedly used to identify failure modes. The 2,000 images used to train the selector are disjoint from the [reserved comparison](reserved-e1.md). No result here is a T2 estimate for that comparison.
