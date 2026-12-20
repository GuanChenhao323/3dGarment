# Can one visual estimate span several subdivisions of a panel pair?

[Earlier edge regression](gather-order-results.md) · [Group feasibility on supplied roles](gather-bindings.md)

Use the original 500 image-to-Program drawings and the same 10,000 training programs. A directed interface here means the set of **predicted gather stitches** from one named donor panel to one named receiver. Preserve every stitch, flip, role and other command. Only change the numerical amount. This representation uses predicted part names. It cannot establish name-free transfer.

## Training and inference

Train a predictor at each ordered panel pair. Count each training design once per pair, independent of edge counts or repeated seams. Use the median multiplier there, reporting how often more than one distinct value occurs. Use the same unit-normalized projected visual features, free intercept, unit ridge penalty and lookup minimum of ten designs as the earlier edge regression. Use a single estimate for the whole interface. The largest generated receiver length gives the tightest acceptable interval for a common multiplier when the true amount is shared. At this length score any candidate by the signed sum of regression weights for training examples accepting it within 3 mm. Maximize over endpoints, midpoints, training values and the median emitted value. Break ties by proximity to that median, then smaller value. If insufficiently supported, use the original emissions unchanged. Do not borrow target measurements.

Use three controls with the same groups. Prior replaces the fitted weights by uniform weights. Rotate shifts the training weights by half the group size. Mean predicts the log multiplier by ridge and clips to training support. Also compare with the frozen emitted, edge hit and edge log predictions. Compare on a shared denominator including failures. First seal eight cases then all 500. The grader alone sees correspondence and labels.

## Decision

The primary comparison is the shared visual hit rule against edge hit and the two same-group controls Prior and Rotate. Report all matched nonmodal hits, correctly directed mean errors, complete programs, complete programs on designs with a nonmodal gather, and one-vote-per-interface all-correct counts among correctly directed nonmodal matches. Separate multi-stitch predictions from singletons. Compare changes by design with a paired percentile bootstrap (10,000 draws, seed 1212). Report whether a selector with access to the answers could complete more programs using the union of old and new numbers independently at each seam. This last result is only an upper bound within those choices.

Advance to projection only if the primary method beats all three controls on nonmodal hits, improves over edge hit by at least two complete nonmodal programs and loses no complete programs overall in aggregate. Otherwise if even the expanded selector recovers fewer than five new nonmodal programs, stop amount-only experiments on these drawings. In that case identify whether the same intervention could change the decision with improved role, matching or numerical support before pursuing it again. The 2,000 reserved images are excluded.
