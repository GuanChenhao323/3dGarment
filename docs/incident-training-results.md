# S286. Incident training recovers additional familiar graphs

[Protocol](incident-training.md) · [Replay](incident-replay.md) · [Results](../reports/panel_tuple_scores.csv) · [Paired changes](../reports/panel_tuple_pairs.csv) · [Decision](../reports/panel_tuple_gate.csv)

The Height planner selects the presence and edge mask of each panel and a set of stitches for each possible pair. We compared four ways of training the same 2,035,164 parameters. Height learns each choice separately before constrained decoding. Repeat counts each cross-panel decision twice in the auxiliary term. Address trains on combinations of the panel mask and all its incident bundles of stitches. Incident also includes every operation category in each combination. All fits learn typed choices in the original term. All use the same original constrained decoding, image information, initialization and 18 orders over the 10,000 training images. No reference or observed tuple list restricts decoding.

Across the 75 slots the auxiliary term sees 7,499 distinct Address tuples or 13,912 Incident tuples. The most varied slot has 1,191 and 2,028 choices respectively. All 500 attempts produced valid structures per model. We reproduced every Height plan and every structural and address grade.

| Model | Right panel count | Right stitch count | Correct multigraph | Signed order | Exact contour | All named stitches | All named commands |
|---|---:|---:|---:|---:|---:|---:|---:|
| Height | 411 | 340 | 331 | 323 | 195 | 155 | 77 |
| Repeat | 411 | 344 | 334 | 323 | 195 | 155 | 78 |
| Address | 410 | 343 | 331 | 314 | 192 | 151 | 86 |
| Incident | 407 | 345 | 338 | 325 | 200 | 151 | 81 |

Incident gained 26 graphs and lost 19 relative to Height. The difference was +1.40 percentage points with a paired 95% interval of −1.28 to +4.08. The 111 unfamiliar contours lost five graphs net (38 to 33). The other 389 therefore gained twelve (293 to 305). The overall gain does not extend to the unfamiliar subset.

The primary comparison against Address gained 25 signed orders and lost 14 (+2.20 points, −0.20 to +4.73). It gained five complete named programs but lost ten (−1.00 point, −2.38 to +0.41). Conditioning the tuple on the operation did not give reliable improvements in both structure and instruction recovery.

## Forty-two unfamiliar multigraphs

| Model | Panel count | Both counts | Graph | Signed order | Exact contour | Complete named program |
|---|---:|---:|---:|---:|---:|---:|
| Height | 24 | 8 | 8 | 6 | 4 | 0 |
| Repeat | 24 | 9 | 8 | 6 | 4 | 0 |
| Address | 22 | 8 | 7 | 6 | 2 | 0 |
| Incident | 21 | 9 | 8 | 8 | 4 | 0 |

Incident gained three graphs and lost three relative to Height (net 0, −11.90 to +11.90 points). Although all eight correct graphs also matched signed order, only four had the correct free edge placement. Neither model reached the ten graph hits needed to qualify. Keep Height as the comparison. [Draw all outputs](incident-drawings.md) to check the actual consequences for coordinates and sewing. Named matches here use training slot identities. The drawing experiment independently assigns generated contours by geometry.

Code at `fc19f9e6`. Training pilot `f2e06e12288c3e56eab0fb2e479bd3d38aeeba8d1f08ef778b5a8808b726bb5b`, full `bdab9e051d27ed9fec98ada93b70465e32abd0be2b6499193c4abedf2cacfa73`. Prediction pilot `4e0bc971cb78431589e4b7cde085908917593811b7c10469a4b5af67825dd014`, full `c9a68c015e5c4d323ffdebe0c547d9bdbb7551a6f53e8237f286046a5240fadb`. Grading pilot `7401a5f98bbd3fb996db0811db65986ece21207bdd31053a20865b63bd5c860b`, full `f5cd5ccdcee9e4a8b00dc73d5a6d2972cc35b9f657703697866e504b437acc1d`.
