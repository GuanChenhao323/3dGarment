# S65. When should the solver keep its changes?

On the 500 development images the S58 treatment recovered 68 complete programs versus 50 for Plain with the training mode, but lost 0.00666 in mean IoU and 0.01074 in stitch F1. On the identical Plain input, S60 Late also reached 68. Only 150 of its 500 solver outputs satisfy their own list. Test whether accepting partial solutions causes avoidable fidelity loss. This is an exploratory study selected after seeing those totals.

Use the already sealed S58 and S60 original coordinates and solutions. The primary comparison fixes the unsigned Plain geometry including its generated stitching. Evaluate all-equality, the training mode and Late on it. Repeat on the Typed structure with unsigned and signed drawing as diagnostics. There is no new fit, image, matching, estimate of reference fidelity or larger motion budget. The selector sees only the predicted pattern and the instructions for the respective solution. Freeze all decisions before reading independent per-case grades.

* Always uses the existing output.
* Complete keeps a successful solve only if the entire proposed list is within the existing 3 mm residual tolerance. Otherwise it keeps the raw drawing and original commands.
* Subset also keeps partial repairs when the set of violations strictly shrinks without any previously satisfied command becoming violated. If the raw and solved drawings both satisfy every command, use the solved drawing as in Complete.

Do not discard any of the 500 cases. No invalid solve may be hidden as a successful fallback. Preserve generation and solver failure counts. Compare T2, independently verified geometry, correct executed list, remaining cutting failures, IoU and geometric stitch F1. An unchanged raw drawing retains the same proposed commands. When comparing with equality also attach the same predicted list to the equality drawing to isolate motion from labeling. Cluster paired differences by the same contour groups. Separate corrections from preventing a regression by comparing both outcomes to the original drawing.

Prioritize Complete over unconditional use for Late only if both fidelity measures stay within .002 of raw, joint hits do not fall, and at least 90% of the unconditional net T2 improvement over raw remains. Use Subset as the second fixed policy under the same checks. Compare with the corresponding equality policy and report changes on both unfamiliar strata. A positive result does not validate prompt-to-pattern generalization, and does not change E1.
