# Is a binary exemption enough to explain seam protection?

The [paired audit](paired-fidelity-results.md) found 16 stationary T2 gains against equalization and six gains involving motion, on the same 500 Program drawings. A solver can protect a valid gather simply by avoiding an incorrect equality constraint. Does executing the direction and amount add value once the equality locations are known?

## Blind interventions

Use the original image-generated Program drawings and all 500 development inputs in order. Every policy receives the same seams and vertices. Use the sealed emitted operations, training lookup and original equality solutions. Start each projection from Raw. Reuse the frozen endpoint solver, guard and 10 mm L1 limit per vertex. Change the operations sent to the solver only. Omission removes the request from both optimization and the guard. Shared endpoints may still move. The independent evaluator continues to check all seams without regard to the exemption.

- **Equal** constrains every pair to equal length.
- **Ratio** uses only the two initial arc lengths and omits equality if the larger is at least 1.1 times the smaller. This is the lower gather ratio in our representation, fixed without validation tuning. It need not recognize ease.
- **Lookup mask** retains only equalities in the training table output. **Lookup full** executes the whole table output.
- **Emitted mask** retains only equalities in the generated program. **Add ease** and **Add gather** keep those same equalities and include just one other instruction family. **Emitted full** executes the whole prediction.

Keep the original ordering and operands in each subset. Check retained stitch addresses and whether equality operands differ between sources. If order differs, explicitly record it. The mask comparison grants the same predicted labels, then discards everything except the equality flag. It is an ablation of execution, with the same generation cost. It does not train a new binary predictor. Masked methods do not earn credit for predicting full instructions.

Run the first eight and then all 500 blind, seal before grading. Replay matching rank, original text, operations and vertices. Reuse a score only for identical coordinates and stitch structure with the same input and reference. Recompute T2 and verified outcomes for the other projections with the original initial transfer, including the equality fallback, cutting and post-solve rematching checks. Keep all failures, no-match cases and generation rejections. Verify the same original T2, verified, mean IoU and stitch F1 scores. Report new repairs and harms relative to the initial matched requests.

## Decision

The primary comparison is verified success for Emitted full versus Emitted mask, then T2. Also report Lookup full versus its mask, both masks versus Ratio and Equal, and Emitted versus Lookup at both information levels. Report paired changes and 95% percentile intervals from 10,000 paired design resamples at seed 1212. Retain the original support for the 16 stationary and six active gains against Equal. Count how many each alternative preserves and verifies and whether it moves the drawing. Treat these selected subsets as mechanism checks only.

For the four emitted policies, count designs where adding either family alone is sufficient to switch a mask verdict to the full one, or both are required. Include reversals. A positive lower interval for verification against the mask supports an incremental effect of full execution on this development set. If full execution brings fewer than three net additional verified designs or is dominated by the mask, inspect any added harms before trying to change the solver. A weak difference still leaves the separate role of instructions for edits. This does not change the reserved protocol or provide evidence outside the training library.
