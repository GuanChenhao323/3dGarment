# S210. Distinguishing the ratio from the size of a seam pair

Among [296 designs with distinguishable amounts](gather-separation-results.md), 143 have the right signed order, 22 also meet the 20 mm placement test and only one passes the remaining checks. There are two possible failures even with correct addresses. The model can choose the wrong ratio between two material lengths, or it can set both lengths at the wrong scale. We intervene on those two quantities separately before changing any training objective.

## Intervention on the frozen construction

Use the image-only Joint plans and Free vector proposals from S206. Retain all 500 designs. Score only at the pre-existing S206 map, with every incompatible plan retained as a failure. This diagnostic uses target dimensions and declarations and cannot supply independent generation scores.

Each ordered stitch contributes two length goals. Write the original predicted goal as a unit direction times a nonnegative magnitude, its Euclidean norm in millimetres. A direction fixes the ratio and the side. The norm treats both sides symmetrically. For the target direction use the declared gather and donor, and equality for every other seam, matching the vocabulary of the original predictor. For target magnitude use the norm of the two actual reference arc lengths. It includes ordinary seams and does not require their lengths to be equal. Leave the target residual checks, including ease, unchanged.

| Arm | Direction | Magnitude |
|---|---|---|
| Predicted | Original | Original |
| Direction | Target | Original |
| Magnitude | Original | Target per pair |
| Both | Target | Target per pair |
| Global | Target | Multiply all original magnitudes by one common factor matching the norm across all pairs |
| Project | Target | Orthogonal projection of the original unconstrained lengths onto the target direction |

Global separates a drawing-wide size cue from per-pair scale. Project is the standard supplied-rule control. It may also change the magnitude. Retain the original two closure steps and every free edge, curve control, action, flip and partner. Replay the original Free and Predicted drawings exactly. Save the goals and drawing outcomes on the research server. No final 10 mm adjustment. A rejected drawing contributes zero. No other arm receives a new correspondence.

## Measurements and decision

Run eight images then all 500. Check the replayed position, cut, length and combined successes against S206 per design. Require all directed reference residuals within 3 mm, no cut failure and overall rigid endpoint RMS at most 20 mm on the same correspondence. Record each criterion separately, paired gains and losses, and 95% intervals by image and by target signed order with 10,000 resamples and seed 1212. Report all images, the 296 separated, 111 unfamiliar contours and 42 novel graphs.

The primary diagnostic compares Both against Direction and Global on the 296. Pursue a learned per-pair magnitude with a separate directed instruction only if Both adds at least ten combined successes over Direction and five over Global, and increases location passes over each. Otherwise check whether correct directions alone add at least five successes over Predicted and retain that question if so. If neither happens, inspect failures remaining with Both before proposing another length model. These thresholds prioritize the next experiment. They do not establish an attainable gain from images.

## Single zero-length side in the reference

The first attempt stopped after crossing 300 images. Its implementation required each reference edge to have positive length. A check over the 6,452 matched pairs found five equality seams on three designs with one zero side. All five partners were positive. Every two-sided norm was finite and positive, as were all predicted norms. The experiment calls for the norm of the pair, so a single zero side does not make the treatment undefined.

Keep the original pilot and protocol in its own directory. Use `pair_magnitude_checked` for the corrected run. Reject negative lengths or invalid norms, retain each zero exactly and compute the original two-sided norm. Keep all designs and endpoints unchanged. Record the affected rows and verify them from the source independently. Report sensitivity of the decision if all affected images are counted as failures, without changing the primary analysis.
