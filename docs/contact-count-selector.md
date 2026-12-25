# S231. Selecting by panel contacts and additional stitches

[Count voting](count-vote-results.md) selected just two of the twenty additional signed orders exposed by the Distinct search. On eleven of those twenty no variant proposed the correct count. Reuse the same generated lists and their private grades. Fit independent readouts on existing image features. The readouts share the encoder with the planner. Their inputs exclude all nine votes, proposal scores and labels at test time. Keep the vote as an external comparator.

## Prediction

A plan contains T stitches on C different unordered pairs of panels, including self joins. Write E = T − C. A contact joining two panels at three edge pairs contributes one to C and two to E. Encode each count independently in bins 0 through 160. Count T once per edge pair. Verify the 301,662 stitches against all 10,000 anonymous training streams. Include a pilot of 128 training images and repeat it exactly.

On the frozen 1,440 standardized features train two networks with identical initial parameters and minibatches. Use a 192-unit linear hidden layer, SiLU, dropout 0.2 and three 161-way heads. Direct trains only T. Joint trains with the mean cross entropy on T, C and E. Use seed 1212, batches of 64, AdamW at 0.003 with weight decay 0.01 and cosine decay to 0.0003 over 12 epochs (two on the pilot), gradient norm cap 1, last checkpoint only.

Score each saved candidate under the following policies, on Original, Degree and Distinct. Break ties with the existing list order.

- Direct uses the direct total logit. Auxiliary uses the Joint total logit.
- Parts, the primary policy, sums Joint logits for the two observed components C and E. This ranks candidates by a product of two predicted marginals. Independence is an approximation. Sum uses the convolution of those marginals at T, allowing every split regardless of the candidate's own components. This tests whether agreement on a specific decomposition is useful.
- Prior uses the product of the two component frequencies in training with add-one smoothing. Rotated uses Parts with the image shifted by 250 positions. Include the first and the previously sealed count vote. A control using the original image and its own list can perform well even with a mismatched extra image score.

## Assessment

Recompile each candidate from anonymous actions and require the original count order. Keep short lists. Save the first eight and all 500 selections before loading S174 and S230 grades. Test count, both counts, graph, signed order, exact contour and complete instructions on all 500, the 111 and 42 structural subgroups and the 159 earlier count misses. Report how many of the 20 new signed witnesses and 11 with no supporting vote each Distinct selector recovers. Count gains and losses for signed order and complete instructions with paired design bootstrap intervals (10,000 draws at seed 1212). Verify the first and voting totals.

Advance Parts on Distinct to independent drawing only with at least five more signed hits than each of Direct, Prior, Rotated and Vote on Distinct and Parts on the other two banks, no loss in complete programs or unfamiliar signed hits against those controls or Joint first, and at least one signed success on the 11. Report comparisons with Sum and Auxiliary for interpretation. If the gate fails, do not promote an alternative after observing these results. If both Direct and Parts fail on all 11, inspect missing support for their target counts and component labels in training before considering more predictors. If either reaches them, check whether it sacrifices more correct first proposals than it restores. No result from this selector by itself establishes geometric accuracy.
