# S450. How often do the same panels disappear together?

The [occupancy tree](occupancy-tree.md) collapsed repeated binary variables while adding a neighbor score. The original network still scored every mask and every link in full. Here we change the weight of the original network decisions and add no retrieved evidence. [S448](expected-seam-edits-results.md) found that minimizing local edits sacrificed complete graphs. We keep the log-score formulation and the named vocabulary of Height.

## Training-only equivalence

Use all 10,000 training designs. Two slots belong to the same group if they have identical nonconstant presence columns over training. A slot can be a named panel, a self seam bundle or an external contact. Do not group complementary columns or assume a shared physical component. Do not constrain the group to stay together at prediction. Rare coincidence on this sample need not generalize.

For 500 development images keep the same Height logits pooled over instruction alternatives. For group size m, compare the following policies against the original legal Height plan.

* Presence discounts the log odds of presence versus absence by 1/m. Conditional differences between nonempty options are unchanged. With consistent presence, the sum of the group's log odds becomes their mean.
* Whole scales all logits in a slot by 1/m. This also reduces the group's influence when choosing among its masks or bundles. It is the primary intervention.
* Permuted assigns Whole's weights to the wrong slots, with one permutation for each of the three slot types using NumPy seed 1450. It preserves the multiset of weights in each type.

The repeated presence event alone motivates Presence. Whole tests the additional assumption that the boundary choices are redundant. All arms keep the same exact endpoint coverage equations, action limit, and operation readout conditional on the selected structure. No reference counts, group identities from the test set or correct pairings enter prediction. Keep rejections as failures. First eight, replay, then the inclusive 500 and replay on one CPU thread.

## Independent evaluation

Report the number of designs violating training co-occurrence, both for reference structures and predictions. Partition missed named panels into singleton training panel groups, completely missed sets of at least two required panel members that occur together in training, and partial omissions. Record extras and correct panel sets. Look at co-omissions on all 500, the 111 unfamiliar contours and 42 training-unseen multigraphs. Also evaluate the reference graph and signed sewing order up to panel renaming, exact discrete contour and named command recovery. Keep the 26 common stitch-count misses separate. Compute paired gains and losses and resample the original reference contour groups on 500.

Advance Whole only if it recovers at least two more unfamiliar graphs than Height, beats Permuted there, and retains at least as many correct signed orders and complete named programs overall as Height. If complete omissions account for more than half of the missed named panels on unfamiliar graphs, check how many omitted groups have positive pooled presence evidence on the correct image before changing the model. If most have no such evidence, mere enforcement of consistency cannot be assumed to generate them.
