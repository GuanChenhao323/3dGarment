# Correct degrees rarely translated into a complete drawing

[Protocol](novel-count-drawings.md) · [Three-arm totals](../reports/novel_drawings.csv) · [Paired changes](../reports/novel_drawings_pairs.csv) · [Prior structural audit](novel-counts-results.md)

Keep the same 42 development images with new panel multigraphs. Only the first row uses the image alone. The two supplied conditions restrict the graph planner using target statistics. All three then draw coordinates and predict requests from the image and selected stream, with the same Separate reader, closure policy and solver. Each arm returned 42 drawings and all solves ran. Image-only scores agree with the [earlier autonomous control](exact-witness-results.md).

| Plan input | Panel graph | Signed order | Exact discrete contour | Complete signed initial map | Cutting failures | T2 | Verified | IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Image | 6 | 4 | 4 | 0 | 19 | 2 | 0 | .6454 | .5406 |
| Image + totals | 17 | 11 | 6 | 1 | 20 | 2 | 0 | .6627 | .5798 |
| Image + degree histogram | 36 | 22 | 9 | 2 | 21 | 1 | 0 | .6751 | .6498 |

The histogram gained 18 signed orders over the first plan, losing none. It gained two complete geometric matches. Both occur among the original 34 quantity misses, including one outside both historical proposal banks. Among the 22 compatible orders, the independent panel assignment left nine designs with incompatible capacities. Five further designs missed sewn edges, four chose different occupied edges and two rewired a partner. All nine exact discrete contours failed complete geometric matching. Both complete matches came from the other 13, where free edges differed.

For the two complete histogram drawings, inspect `grades.profile.scores` on the server with `complete == 1`. Both pass the generated requests and fail the independent full program. They have 16 of 50 and 11 of 56 matched seams over tolerance after solving. One has a cutting failure. This distinction matters even with the correct number of partners at every degree. Across all 42 the histogram caused four new cutting failures and resolved two.

**Decision.** A new degree predictor alone is a low priority. Under reference degrees the coordinate path still failed 20 of 22 signed orders, and the two complete drawings failed verification. We next [intervene before closure](novel-closure-results.md) while preserving the same generated streams. This subgroup cannot estimate accuracy on a different component library.

Code 400a22f9. Drawings first 1998becd9ba868513b55653c218760eb06a884952ea7aed86529b8df322231a3 and full 85729e5fc6ca5880e357e44f3609df18859010d90f9e7d306095ad5bc8beec6e. Grades first ca0e2603a4966eb5b5f76469e121db4bffc8c2aaa31421bc9bbd71b5ee19b345 and full 870fb26dc0bdf98946e5605e98c5e997c003d5bf98246405da06bdcdae683cc9.
