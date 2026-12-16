# Can panel geometry learn which assignments preserve the sewing graph?

[Curve64](contour-proxy-results.md) identified 89 of 103 conflicting panel assignments but also flagged ten complete ones. We test its training value using the same 10,000 training designs and 500 development images. These data have informed prior model choices. The reserved test stays separate.

## Geometry and incidence

For each training garment retain the original training action sequence. Decode predicted curve types and controls on that sequence with the frozen image network. All straight, quadratic, cubic and signed-sagitta edges participate, including free edges. Sample each edge at 32 uniform parameter intervals, center the polygon by area centroid and resample its perimeter at 64 equally spaced points starting at its first vertex. This differentiable approximation uses a fixed subdivision count, whereas the diagnostic used adaptive curve flattening. Check curves, arclength, gradients, joint translation and the sign of the sweep on small examples. The target uses training vertices and training curves only in the loss.

Let C be the symmetric mean closest-point distance in mm between each predicted and target panel. Let D be the mean diagonal cost in the paired training order. Let G be the minimum summed cost over panel permutations preserving the training stitch multigraph minus the unrestricted minimum, divided by the number of panels. Include loops, parallel stitches and isolated panels. Repeated panels can exchange identities whenever incidence permits it. Both minima are over the whole garment. Compute the active permutations without gradients and differentiate the selected costs. Use zero gradient for tied minima within 0.00001 mm in total. The objective does not require a particular edge correspondence, flip, donor or amount. The original geometry terms remain active.

* Free is the archived vector predictor.
* Shape adds 0.25 D / 120 to the original loss.
* Graph adds the same term plus G / 120.

Pool the sums over the panels of the batch. The comparison between Graph and Shape isolates the assignment penalty. Train with the original initialization, 18 epochs, 32 designs per batch, seed 1212, optimizer, schedule and clipping. First run two epochs on 128 designs. Require exact replay of the original Free losses and weights, checked agreement of the newly extracted frozen curves with every cached sewn edge, finite gradients and an active gap. Save the order hashes, counts and loss history. Pass no references or assignments at inference.

## Evaluation

Use Joint plans on the 500 images, frozen Separate instructions, two closure steps and the original final projection with 10 mm L1 displacement per vertex. Require unchanged stitch addresses, controls and placement. Replay the Free baseline. Check 16 designs before each full stage. Seal all generated outputs before independent grading. Include all rejections and solver failures. Verify complete matches, cutting, panel IoU, pairing F1, T2, directed deviations, self-compliance, program recovery, whole-design verification and joint success. Retain the earlier support strata. Compare Graph minus Shape first, then each versus Free. Use paired intervals by design and signed target graph with 10,000 resamples and seed 1212.

The main endpoint is independent whole-design verification. Advance Graph only if it verifies more designs than both controls, does not reduce joint success, IoU or F1 or increase cutting failures versus Free, and improves complete assignment over Shape. Also record transitions from panel and edge conflicts to complete assignment. Gains in approximate agreement alone cannot establish better patterns. The inference graph and independent matcher remain fixed. Neither comparison can establish improved generation on topologies excluded by the planner.
