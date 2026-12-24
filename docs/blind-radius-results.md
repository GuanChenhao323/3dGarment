# Early construction improves verification but increases cutting failures

The [registered development comparison](blind-radius.md) failed its joint decision rule. Early construction verified 13 more drawings with signed correspondence than Wide, while 16 more drawings failed the cutting check. We retain both late controls.

## Image-only projections

All five methods returned 500 drawings. Early closes the drawing using predicted gathers and then projects within 10 mm. Wide starts from the neutral drawing. It receives the larger of 10 mm and the peak displacement of the Early result from that same neutral drawing. The radius grew on 401 designs. The two methods can follow different paths and use different initial correspondences. They share a final displacement envelope, without access to reference instructions. Mean peak displacements were 27.073 mm for Early and 25.400 mm for Wide. See [movement](../reports/blind_radius_motion.csv) and [all scores](../reports/blind_radius_scores.csv).

| Method | Complete initial | Signed verified | Signed Joint | T2 | Cut failures | IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal10 | 181 | 64 | 35 | 101 | 76 | .740744 | .768760 |
| Late | 181 | 85 | 72 | 123 | 73 | .742812 | .768804 |
| EqualWide | 181 | 77 | 35 | 156 | 71 | .730105 | .751594 |
| Wide | 181 | 98 | 79 | 166 | 64 | .737417 | .763486 |
| Early | 184 | 111 | 87 | 181 | 80 | .740994 | .769419 |

## Early minus Wide

Signed verification gained 16 and lost three, a difference of 2.6 percentage points. The descriptive 95% paired interval was 1.0 to 4.4 points. Signed Joint gained 11 and lost three, or 1.6 points (0.2 to 3.2). Cutting failures increased on 18 designs and decreased on two, or 3.2 points (1.6 to 5.0). Mean IoU improved by .003577 and mean F1 by .005933. The [gate](../reports/blind_radius_gate.csv) failed on cutting. Differences in verification and cutting failures can occur on different garments. The [paired results](../reports/blind_radius_pairs.csv) use 10,000 design resamples with seed 1212.

## What changes on identical neutral drafts?

At both radii the predicted gather policy gained 22 signed verifications and lost one against equality. The net effect was 4.2 percentage points at each radius (2.4 to 6.0). Enlarging the radius added 13 signed verifications for either policy. Equal10 and Late had the same initial drawings and pairings, as did EqualWide and Wide. For these comparisons, changing the operation alters only execution before grading. The larger signed Joint differences also reflect instruction recovery, including attached ease declarations. These counts cannot establish an advantage over a trained lookup.

Of 111 unseen signed contours, Early verified three with signed correspondence and Wide one. No method achieved even complete initial matching on the 42 new panel multigraphs. These development results do not resolve the reserved comparison. The next decision is whether a local geometry guard can avoid the added cutting errors while retaining the verification gains.

## Reproduction

From the research checkout with scripts on PYTHONPATH, run `experiments/structure/blind_radius.py ROOT` before `experiments/structure/grade_blind_radius.py ROOT PAIRED REFS`. Add `--published` for existing archives. The blind receipt is `e26c3d2fe7a7a96c026258845f7b28b35a1943c54500df8a68c976e9b528bdde` and the grading receipt is `7c56e10f23244259e43d039e6ed9447cdc937ba3557c29544c2abe20c57f82c9`.
