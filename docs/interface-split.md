# How many missing stitch counts reflect an interface split?

Of 478 Shared projections that satisfied their executable instructions, [292 lacked a complete initial match](shared-budget-results.md). Their stitch count differed from the target in 159 cases. Counts are fixed by the Joint action stream before the neutral coordinates change. We reuse all 500 development designs, the 159 selected cases, their same-panel-count subset of 79, the 111 unfamiliar contours and the 42 novel multigraphs. This is a post hoc structural diagnosis with no change to the garment score.

[AutoSew](https://arxiv.org/abs/2602.22052) studies multi-edge annotations when inferring stitching on supplied contours. [GarmentCode](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/garmentcode/interface.py) can represent a sequence of edges as one interface. A generator can also omit a panel entirely. Distinguish those cases before designing an interface predictor.

## Test on the original action stream

For each pair of distinct panels, contract every maximal chain of adjacent sewn edges whose partners are consecutive on the other panel in the direction specified by their common flip bit. Check adjacency on the full cyclic boundaries. A free edge, changed partner panel, gap or changed flip interrupts a chain. Leave self-stitches alone. Keep cyclic order, orientation, partner identity and free runs. A fully paired cycle becomes one interface on each side. Compare the canonical reduced contour with free runs collapsed on both predicted and target sides. Also count agreement when retaining the exact number of free edges.

This is a generous test of compatibility under this particular convention. It ignores corners, physical lengths and command changes within a chain. It cannot certify that two instructions should merge, or equate two patterns. Count it as an opportunity for an instruction-aware test only when the reduced contour with free runs agrees on at least half of the 79 same-panel-count cases. Otherwise focus on structural proposal coverage.

## Alternative image predictions

Use the archived [four original Joint proposals](degree-coverage-results.md) and [nine typed-family fits](graph-ridge-results.md) on each image, including repeats. Check the original first Joint stream and the existing nine-way plurality choice. For each bank and their union report whether **any one** complete plan matches the original stitch count, both counts, multigraph, signed sewn order, free runs or exact contour. Also separate proposed counts that are too small, too large or correct on the Joint stream and whether the alternative counts bracket the target without containing it. These are target-assisted ceilings on the listed proposals. Count image-level hits, never mix parts of different proposals. Keep all original false positives and failures in the denominators. Do not infer garment success from any ceiling.

If the union supplies the original signed order on at least half of the 159 misses, investigate selection among complete alternatives. Otherwise prioritize generating missing plans. Separate failures with and without both counts available. Use a pilot of ranks 1–8 before aggregating all 500. Bind all source archives and check the previous Joint, four-way and Vote totals before releasing tables.
