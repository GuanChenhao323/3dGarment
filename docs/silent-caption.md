# What does the model learn from a description at inference?

The [original description test](caption-topology-results.md) shifted captions between designs. A misleading description can damage a plan even if the aligned description adds nothing to an image. The [graph supervision study](graph-normalization-results.md) identified 69 cases with a familiar panel graph and an unfamiliar signed contour. Use these observations to specify the following exploratory study before decoding.

## Frozen interventions

Reuse the original 500 development images, the original stored image and description logits, the same image features and two frozen models. Only 337 images have description vectors. The remaining 163 are an identity check. No new descriptions, model selection, refitting, per-case routing or use of reference geometry at inference. The text encoder filtered measurements but program-derived information cannot be excluded. Missing descriptions occurred in training.

Write J(x) for Joint's image logits, C(x,t) for Caption's logits and C(x,0) for the same Caption model at zero text. Compare the following scores with the unchanged port-cover decoder.

| Name | Score |
|---|---|
| Joint | J(x) |
| Silent | C(x,0) |
| Caption | C(x,t) |
| Shift | C(x,rotated t) |
| Transfer | J(x) + [C(x,t) − C(x,0)] |
| Placebo | J(x) + [C(x,rotated t) − C(x,0)] |

The direct contrast Caption versus Silent holds every weight fixed. For any binary outcome its paired difference plus Silent minus Joint exactly decomposes the previously observed difference between Caption and Joint. Transfer applies only the change in option scores induced by a description to the old image predictor. Logit scales can differ across models. Use coefficient one once, without tuning. This intervention requires both models. Placebo tests specificity using the existing deterministic half-rotation. On a missing description, Silent must coincide with Caption and Transfer and Placebo must coincide with Joint. Check the actions and scores. Preserve rejection and solver failures.

## Evaluation and decision

Use the original ranks 1–8 and 113–120 as a pilot, then all 500. Seal plans before comparing to the independent references. Split the 500 into 389 familiar contours, 69 new contours on familiar graphs and 42 unseen graphs. Show these totals and the caption-available subsets. Report both counts, stitch undercounts and overcounts, anonymous multigraph, signed sewn order and exact discrete contour. Use paired differences with 10,000 resamples of designs and of reference contour groups at seed 1212. Intervals are exploratory. The primary information question is multigraph recovery for Caption versus Silent on the described members of the 69. Also report joint coverage with Cache and Joint on these images, separating what removing the caption alone recovers.

Advance Transfer to common drawing and seam execution only if it gains at least five graphs against both Joint and Caption on all 500, beats Placebo there, keeps at least Joint's exact contour count and loses no graphs against Joint in either unfamiliar stratum. If the direct effect on the 69 with descriptions is positive, test whether text can resolve the specific mistakes of the visual model. If it is nonpositive, distinguish errors shared across all usable inputs from errors attributable to the model trained with optional text. A failure of either intervention does not establish ambiguity of the input itself.
