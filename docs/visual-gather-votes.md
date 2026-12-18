# Can a rendering resolve the amount at a generated gather?

The [reference intervention](chord-reach-results.md) found a substantial sensitivity to numbers on the complete 8B Program drawings. We test if the image adds useful information to the directed stitch address. We keep all 500 paired development inputs, including parse failures, and use the original local 10 mm solver for every method. The larger 20 mm budget in the diagnostic does not become a default.

## A regression over acceptable amounts

Index the 10,000 training programs by directed gather address, flip and both panel edge counts. Fall back to the same key without edge counts when fewer than ten training examples apply. Retain the emission if both supports are too small. Freeze everything except the amount at a predicted gather. Keep the generated receiver length L. For each training amount r a candidate v hits when |v − r| L ≤ 3r. Candidates include the emission, training values, closed interval boundaries clipped at 1.1 and midpoints between consecutive boundaries. Keep an emission on tied maximum score, otherwise prefer the nearest maximizer and then the smaller one. Ignore score differences within 1e−10. Retain the emission on degenerate receivers.

Use the frozen projected visual features, standardize by training statistics with SD floor .01, clip to five standard deviations and normalize each image to unit length. For each address fit ridge regression with a free intercept and unit penalty. The target for any proposed amount is the vector of its training hits, evaluated at the generated receiver length. Compute the common vector of linear weights once per address and query. These weights can be negative. They score candidates and are not probabilities. Do not infer new types or change a donor. Compare four policies.

* Emitted keeps the original Program output.
* Frequency uses the mean training hit instead of regression.
* Image predicts the training hit from the aligned image.
* Rotated fits the same regression after rotating training images by half the count within each selected address, keeping targets in their original order. Evaluation images remain aligned.

The feature cache and programs must use the same frozen pairing and rank order. The prediction stage reads only the training programs, visual cache, generated answers and their existing projections. Seal ranks 1–8 before all 500. Require the original projection to replay exactly in the pilot. Reuse a solution only for identical operations on the same drawing.

## Independent decision

Grade the sealed drawings by original correspondence, reference declarations, cutting and independent rematching. Count matched nonmodal gather hits, complete instructions, T2, verification, satisfaction of the predicted operations, Joint, repairs and harms, IoU and stitch F1. Include all 500, the 303 with at least one nonmodal gather, the 37 complete drawings within these 303, and novel contour graphs. Compare Image to each control using 10,000 paired resamples of the original reference contour groups, seed 1212. These are repeated development analyses.

Advance Image only if it beats every control in nonmodal gather hits and Joint on all 500, gains a nonmodal Joint over Emitted, loses no verifications in aggregate against Emitted and sacrifices at most .005 each in mean IoU and F1. As a diagnostic, allow a reference selector to pick among these four outputs per design. Also measure whether some choice at each individual address would recover all the instructions, without claiming that a new combination would solve. If this latter coverage adds fewer than five nonmodal complete programs beyond Emitted, redirect work to the generation of complete stitch graphs before further tuning this decoder.
