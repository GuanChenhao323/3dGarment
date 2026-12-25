# S238. Predict a monotone fraction curve from the garment

The [S237 oracle](amount-order-test-results.md) shows that a different curve for each design can accommodate 51 of 70 directed sets on separated designs. This may require knowledge of the target. Can a small network infer a useful curve without it? [MoGe-2](https://arxiv.org/abs/2507.02546) separates relative geometry and metric scale, predicting scale from an image token in its [implementation](https://github.com/microsoft/MoGe/blob/main/moge/model/v2.py). We adapt the idea of retaining relative predictions. A single scale need not fit the gather instructions on different parts of the same garment.

## Prediction

Keep the S229 Original generated layout, role and donor decisions. Each emitted gather has a frozen 64-dimensional donor state and a fraction median b in 0 through 128. Map b/128 through an increasing piecewise linear curve on eight equal intervals. Its left value is 0.25 tanh(a). Each increment is exp(2 tanh(w_i)) / 8. Clip the result to [0,1] only for decoding. Return a continuous ratio by undoing the original normalized removed-fraction transformation. All outputs start at the identity. The head has the S229 1440 to 16 direct image projection, concatenates it with the 64 hidden features and uses a 32-unit hidden layer and nine outputs. SiLU after each hidden layer.

- Edge uses one head evaluation per gather from its frozen state.
- Hidden uses the mean of the requested states within a garment and zeros the direct image input. Frozen states still depend on the image.
- Shuffle uses this same mean and a fixed permutation of the direct image branch over training designs with gathers, seed 1212. Give it the correct image at inference.
- Garment uses the mean and aligned image features during training and prediction.

Use S229 training features and labels. Supervise the unclipped normalized fraction with smooth L1, beta 0.02, averaged first by design. Use the same 12 epochs, batches, optimizer and training seed as S229. All arms have identical tensor shapes and initialization. Fit twice on the first 128 designs for two epochs to check replay, then use all 10,000. Evaluate one sealed pass on the 500 development images. Recompute the original predictions from their inputs. Never condition test-time curves on the target donor, program or geometry.

## Decision

Keep S236's fixed signed assignment and count all failures. Report complete requests on 500, 338 requiring gathers, 296 separated, 111 unfamiliar contours and 42 new graphs. Include gains and losses and paired plan bootstrap intervals against Original and the three trained controls, using seed 1212 and 10,000 draws. On the 70 separated designs with the right donors check errors on all 374 requests. Verify garment curves against the per-design S237 bound. Compare diagnosed successes with [S229 Panel](panel-amount-results.md), which reached two separated successes.

Require Garment to add at least five separated designs versus Original, exceed each trained control on separated designs, and lose no overall completions against Original before redrawing. An interval spanning zero prevents a claim of reliable improvement. If this fails, stop fitting these curves. Distinguish an inadequate family from an unsuccessful fit by testing whether even reference-selected curves with the same knots can reach the goal before considering a change of representation.
