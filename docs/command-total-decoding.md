# S320. Select command types before directions and continuous values

[S319](boundary-command-support-results.md) found that every wrong type set on the S314 Joint signed matches had an incorrect number of gathers or ease commands. Keep those same image-generated plans, masks, link groups, flips and candidate vectors fixed. A vector covers all links between two panels. The entire vector must come from one training refinement. The independent validator can rename panels and cyclically shift the start, with one correspondence for all links as in S316.

## Choices with identical information

* Emitted takes the most likely refinement of the chosen bundle. Mode takes the most frequent training refinement. Reproduce both archived outputs.
* Type sums probabilities of refinements having the same vector of command types, ignoring donor directions and numerical classes. Select the most likely type vector at each bundle. Within it retain the most likely original refinement including its amounts.
* Totals uses the same type-vector masses. Sum over all combinations by convolution in the number of gather and ease operations. Pick the most probable pair of totals, assuming conditional independence between bundles given the image and generated options. Among combinations with those totals maximize the sum of log type-vector masses. Then recover the same within-type choices as Type. Use first-occurring vector order and prefer smaller totals lexicographically on ties. Cross-check with enumeration on small cases.

No additional network, image, oracle or fitted coefficient enters. The classification split between minimum and larger gathers is already present in the frozen reader. Test the first eight, replay, then seal the 500 choices before joining the references. For diagnosis only supply the reference totals to the same constrained maximizer after sealing. Report infeasible totals and keep them as failures. The earlier bundle ceiling can choose the whole vector after seeing references.

## Decision

Score every method on 500, 111, 42, 27 new and 309 retained cases. Measure correct totals on signed matches, entire set of types, directions and values with both signed and exact structure, paired transitions and 95% intervals using the earlier contour bootstrap. The primary comparison is Totals versus Type for signed type agreement on 500. Also report both versus Emitted, Emitted versus Mode and the reference-count control versus Type. A gain in type is insufficient by itself. Prefer a new reader for further work only at five or more net type gains, nondecreasing directed and complete program counts against Emitted on 500, and no loss of type on the 42. This does not supersede the drawing gate. If true totals recover at least half the original type failures but autonomous totals do not meet the gate, test a separate predictor of count evidence. Otherwise examine the allocation of types at fixed counts. No access to the reserved test.
