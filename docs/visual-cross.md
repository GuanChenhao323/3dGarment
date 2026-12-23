# S98. Do the two image descriptors make complementary sewing predictions?

[S97](reader-overlap-results.md) found that 33 of the 42 unfamiliar designs had a supplied seam whose type all five aligned readers missed. Those readers shared the same image comparison. Change it in both proposal and command prediction, and cross the two decisions. Use only the pinned S90 caches. This is a change in how evidence from the same render is used. No additional input, supervision, or access to the target pattern during generation.

## Prediction before grading

Keep S92 Flat's full 3,318 states, Plain scores and reciprocal search with 20,000 nodes. Take the first layout only. Keep the S94 Adjacent role predictor and its training medians. Refit both parts on the same 10,000 training programs with ridge 0.05, a free intercept, the same training-only feature standardization and five image kernels.

- Cells uses the mean RBF similarity over six horizontal bands of the 12 by 12 grid of local image statistics.
- Vision uses four frozen Qwen3-VL quadrants with equal weight.
- Mean averages Cells and Vision and must reproduce the original layout and commands.
- Product multiplies Cells and Vision entrywise. Pairs with high similarity in both modalities contribute to this kernel.
- Square squares Mean entrywise. It controls for a sharper similarity while retaining both within-channel and cross-channel interactions. Its difference from Product is one quarter the squared channel difference, entry by entry.

Use the same input image for each of the 25 layout and reader combinations. Include a displaced Product reader on each layout, shifting the residual query by 250 modulo 500. Missing layouts and truncated searches stay in the denominator. Match the number of training examples and the inference decision rule, without claiming equal wall time. Check small matrix fits on the first 128 training images before the full fit. Seal the 16-image pilot, replay it inside the 500 and seal autonomous results before opening the S95 supplied inputs. Repeat the same six readers with those exact boundaries and score only after sealing. Check the Mean arm against S94 and S95 on every case.

## Measures and decisions

Report graph, discrete layout, all types, direction and numerical success on first generated outputs using S96's anonymous cyclic test and the original 3 mm request check. Supplied edges use exact identities. Include all 500, 111 unfamiliar contours and 42 unfamiliar graphs, with paired gains and losses and group bootstrap intervals. Include type confusion counts. The supplied branch is diagnostic. No predicted operation changes a scoring target.

Primary comparison is Product on both stages versus Mean on both. Also report each alternative's own layout and reader, Mean layout with the alternative reader and the alternative layout with Mean reader. Screen each aligned alternative for a coordinate trial only if it adds at least five numerical successes on the 500, loses at most five exact layouts, loses no numerical hits on the 111 or the 42, and has no capped searches. Require a win over Square and the displaced reader on numerical successes to attribute an advantage to aligned cross-channel interaction. Report all exploratory tests without treating them as confirmation.

For the supplied layout, compare the five aligned predictions with the S97 per-seam upper bound on the same edge identities. Count previously shared type misses, individual seams now covered, and designs for which every missed type becomes available. Compare standalone successes with perfect choice of one whole list and with per-seam choice. For generated outputs, allow only a full design selected among the five diagonal policies and separately among all 25 aligned pairs. No mixing different cyclic correspondences. If fewer than five of the previous 33 unfamiliar failures can be restored even by adding per-seam choices, stop rearranging those scores for that subset. If the upper bound adds at least five numerical successes on generated inputs but the primary method fails, localize which stage could recover them before spending compute on a selector. No E1 access or physical claim.
