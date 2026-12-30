# S398. Predict which panel degrees belong together

In the [bounded score test](all-layout-rivals-results.md), even ideal changes of ln 2 to individual options could recover at most two additional graphs on the local menus. Here we remove that menu restriction and score pairs of panels jointly. The [occupancy tree](occupancy-tree.md) used frequencies of binary presence among retrieved designs. The proposed factor predicts the joint distribution of two degrees from the input image. A degree is the number of sewn boundary positions, including both ends of each self seam. Absence has its own state, distinct from a present piece with zero sewn positions.

## Training and fixed comparisons

Use the archived Joint reader, frozen image descriptors and 10,000 training structures. For every pair of different panel slots that have ever been directly stitched, compute empirical mutual information of their degrees over all training rows. Greedily take the highest positive values without cycles, ties by ascending slot indices. This restricted maximum spanning forest is inspired by [Chow and Liu](https://cs.nyu.edu/home/people/in_memoriam/roweis/csc2515-2006/readings/chowliu.pdf). An edge of the forest is a scoring interaction. It does not require a stitch in an emitted design.

Fit an auxiliary image network to predict a complete table for every forest edge by summed categorical cross entropy. Use a shared linear layer of width 256 with GELU and 0.2 dropout, then a linear map to all cells. Keep the original regional features and normalization, seed 1212, AdamW at 0.003 with cosine decay to 0.0003, weight decay 0.01, unit gradient clipping and the same minibatch order for 18 epochs. Run a two-epoch, 128-image pilot before the full training split. Verify replay of the pilot. The extra predictor has a separate parameter and training cost. This is a diagnostic on the slot planner.

Pool Joint's mask probabilities by panel degree. For each selected edge ij, take its positive predicted table K after mixing 1% uniform mass into its softmax. Use [matrix scaling](https://arxiv.org/abs/1609.06349) to fit K's rows and columns to the original image's Joint degree marginals pᵢ and pⱼ. Check maximum relative error below 1e−7. Add log(Pᵢⱼ/(pᵢ pⱼ)) for the selected state pair to the original score. This preserves the separate panel marginals in the forest distribution before imposing legal seam coverage. It does not preserve them after that restriction. A rank-one kernel yields no interaction. No clipping of the log correction or tuning on the 42.

* Aligned uses K predicted from the input image.
* Shift uses K from the image 250 ranks away.
* Mean averages the predicted K tables across all 10,000 training images.
* Joint uses the unmodified scores.

Always scale to the original image's marginals. Hold the full original structural vocabulary, port constraints, 2,000-node search limit and command readout fixed. Use transport variables tied to the selected endpoint states. Check the chosen score and coverage. A solver failure counts as rejection. Exercise toy masks including isolated panels, loops and forbidden cycles, independent kernels, numerical scaling and exhaustive search. Replay the first eight blind predictions before sealing all 500. Grade eight then all against the independent references.

## Decision

Use the [S385 groups and thresholds](edge-partition.md). Advance Aligned to drawing only if it adds three net multigraphs and at least one signed order over Joint on the 42, retains the count of correct graphs on the nested 14, loses at most five signed orders and five full programs overall and has no failures. Also require strictly more multigraphs than both controls on the 42 to attribute an advantage to the image-specific interaction. Report paired changes, contour intervals, number of changed plans and full command recovery. Keep failures in the denominators.

To interpret a failure, score the true training-defined panel states under all three rescaled pair tables on the same development images. Report total interaction log score relative to independent marginals and matched versus displaced differences by design. This diagnostic may use reference slot names only after prediction. If the correct image improves true pair scores on more than half the 42 yet fails the graph gate, inspect legal layout competition before changing the predictor. Otherwise stop pursuing this image-pair head.
