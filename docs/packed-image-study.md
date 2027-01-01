# S509. Predict pooled edges from the same images

## Question and information

[S508](packed-seam-queries-results.md) found a lossless layout when supplied with the answers. Does it still recover partners and panel divisions with no test-time boundary information? Use the original training 10,000, development 500, unfamiliar contours 111 and unfamiliar multigraphs 42. No E1 inputs. Predict one design per image using the same frozen spatial and regional features and training normalization as Height. Use no panel names, partner classes, layout prototypes or external paper patterns. Retain serialization order as an inductive bias.

## Matched fits

Train Plain on coordinates, curve kinds, number of edges, panel endings, role, flip and partner. Train Program with exactly the same architecture plus a loss on declaration class and log amount. Plain must never use the declaration targets. Keep both heads instantiated, with the inactive one ignored. The first and second operands define the bipartition in both arms so Plain has no direction labels derived from declarations. After assignment Program selects equality, ease on side 0 or 1, or gather on side 0 or 1. Move the command to the predicted donor via the S508 codec and require exact transport. Keep predicted ordered operands distinct from physical flips.

Condition the edge decoder on training counts, predict counts by image-only argmax at inference. Absolute position from both ends of the list and signed pair offsets may help with shifts. Supervise both directions of the partner matrix. Balance roles, segment with at least three edges and solve a linear assignment. Draw the decoded panels directly from the vertex, curve and placement predictions with the original anonymous coordinate transform. Archive the raw plans and drawings per example. No correction or oracle selection of shapes.

Use seed 1212, identical initial parameters, batches, AdamW, clipping and cosine schedule as in S507, 128 examples for two pilot epochs then 10,000 for 18 epochs. Verify deterministic replay. Test both branches and agreement on structural labels. For generation and scoring run eight first and replay, then all 500 and replay.

## Decision

Primary endpoint is recovery of signed sewing order including flips. Report count hits, exact ordered panel lengths, valid compiled designs, correct panel and seam totals, incidence, signed and exact contours and complete declared programs within 3 mm under one signed correspondence. Plain defaults to equality for the declaration checks. Report paired wins and losses. Also measure ordered edge address pair F1 as a diagnostic sensitive to reindexing, credited only for matching panel indices and edge indices. Separately repeat decoding replacing only edge count by the reference count. This is a privileged diagnostic. Never let it supply the main prediction. Keep all failures in the denominator. Compiling is not a geometry validity test.

Compare with the historical Height signed counts 323, 32 and 6. If either blind arm reaches half its signed count on the 500 and at least six on the 42, advance to paired numerical solving and independent shape checks on that arm and its control. Otherwise prioritize structure. If the count intervention gains at least 25 signed orders on 500, investigate count inference first. If it fails to do so, separate errors in panel partition from partner assignment before expanding training. Preserve both models and continuous outputs regardless. This development decision does not change the 2,000-design test.
