# Redrawing independently predicted panel graphs

The [coverage analysis](cross-generator-results.md) found 13 designs where either 8B model generated the missing panel graph. We tested whether the small drawing model could turn those graphs into verified patterns. Following the [protocol](redraw-drafts.md), we ran every proposal on all 500 development images before identifying those 13. The reserved experiment remained closed.

## One proposal at a time

The frozen drawing model saw an image feature and a stream of panel boundary operations with stitch partners and directions. For the 8B proposals we sorted panels by generated name, removed the names and discarded all coordinates and instructions. Panel order can still convey identity. We checked that the conversion preserved the predicted stitches. The drawing model, Separate instruction reader and projection were common to all rows. Separate predicts equality and gathers and cannot request ease. This comparison therefore has a different control from the [eight initial schedules](typed-construction-results.md).

| Plan source | Rejections | Correct graph | Complete match | Verified | Verified with full instruction recovery | Mean panel IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | 0 | 316 | 184 | 115 | 60 | .7410 | .7694 |
| 8B Geometry | 26 | 192 | 138 | 90 | 50 | .6187 | .5557 |
| 8B Program | 32 | 185 | 128 | 88 | 47 | .6052 | .5424 |

Rejected generations count as failures with zero IoU and F1. Geometry gained nine verifications over Joint and lost 34. Program gained eight and lost 35. The paired changes were −5.0 and −5.4 percentage points. The corresponding 95% bootstrap intervals by design were [−7.6, −2.4] and [−8.0, −2.8]. By the 325 signed contour groups they were [−7.72, −2.41] and [−8.27, −2.79]. Neither alternative produced a complete match on any of the 111 unseen signed contours. All three failed to reach a complete match on the 42 training-novel panel graphs.

## How much could knowing which proposal to use help?

Each endpoint below allows choosing either 8B proposal with knowledge of the reference. Each success has to occur on a single drawing. Original 8B outputs used the Procedure reader for Geometry and emitted instructions for Program. Comparing them with the redraws changes both the coordinates and the instruction source.

| Subset | Verified on originals | Verified on redraws | Gained | Lost | Joint success on originals → redraws |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 500 | 91 | 95 | 13 | 9 | 74 → 51 |
| 303 misses across the eight schedules | 11 | 8 | 2 | 5 | 7 → 2 |
| 13 opportunities within those misses | 3 | 4 | 1 | 0 | 2 → 2 |

Eight of the 13 opportunities reached full correspondence after redrawing. Four had both a correct panel graph and a verified drawing. Only two also recovered the instructions. Across all 500, the two redraws together covered ten verified designs missed by Joint and missed 30 that Joint verified. For joint success the corresponding counts were two and eleven.

We had required five verified graphs out of 13 and ten additional verifications over Joint. Only the second threshold was met. We retain Joint and stop selection work on this pair. The [presence experiment](presence-mass-results.md) identifies a separate issue with partner choices even when the predicted panel set agrees with the reference.

[Scores](../reports/redraw_scores.csv) · [Paired differences](../reports/redraw_pairs.csv) · [Transfers](../reports/redraw_transfers.csv) · [Decision](../reports/redraw_decision.csv) · [Replay](redraw-replay.md)
