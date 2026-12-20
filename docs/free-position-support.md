# Which contours are attainable without revising a sewn order?

Post hoc diagnostic after [grading the layouts](free-positions.md). Only 181 of 309 correct orders produced exact contours under Roles. Determine whether there is an available mask assignment for each missing contour. This audit uses reference answers. It cannot select the reported model, alter any generated drawing or change the ongoing geometric experiment.

For a fixed generated order, an orientation-preserving match of connected sewn components is determined by the image of one sewn endpoint. Propagate both successor and partner links, checking flips. At each mapped panel the target fixes the number of free positions after each sewn position, including wraparound. For completely unsewn panels only the total edge count matters. A candidate mask fits exactly if its cyclic gaps in source rank order agree. The start of the serialization remains free within the gap crossing the cut. Distinguish four possibilities.

1. Keep the single Roles mask per panel.
2. Choose among the six already produced masks independently per panel.
3. Choose every panel mask seen at that name and degree in training, retaining the source only for an unseen degree. Ignore the predictions.
4. Allow arbitrary gaps. This must reproduce the signed-order score. With the additional operation requirement it must reproduce the signed full-program score.

Minimize the number of changed panels from Roles independently in each component match and solve the minimum-cost assignment of components. Repeat with the common numerical command requirement. Recompile every feasible witness and recheck its discrete contour and the common correspondence. Preserve failures. Report the 89 proposals outside the old mask or bundle catalog separately. For the discrete predictions, count how many matches still require an unobserved mask or bundle after remapping at the original named addresses. This is a local membership check, not a proof that another serialization is impossible.

If at least half the failures among correct orders are reachable by selecting among the six produced masks panel by panel, evaluate how to choose between the existing options. If more than half of the reachable misses need at least two changed panels, seek a common cause across panels. If the training dictionary itself excludes over half, change the mask representation first.
