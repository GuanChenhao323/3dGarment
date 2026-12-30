# S367. Would a different assignment explain the coordinate gain?

[Protocol](drawing-assignment-cross.md) · [Crossed scores](../reports/drawing_cross.csv) · [Potential additional passes](../reports/drawing_cross_limits.csv) · [Code](../experiments/structure/drawing_assignment_cross.py)

We restored the three [S349 outputs](joint-command-drawings-results.md) for each of 500 development designs. All three execute the same Aligned instructions. A receives Aligned while drawing. M receives the training mode while drawing. Free uses a different coordinate model that sees neither command list. For a given column the image-generated stitch partners, reference addresses, operations, donors and numerical requests remain identical across rows.

## Complete fixed checks

A fixed pass requires full correspondence, correct issued instructions, both issued and reference residuals within 3 mm, and a clean cut. The independent evaluation also checks transfer after projection and T2. We verified each diagonal against the original per-design scores. Entries are counts before and after the original 10 mm projection.

| Coordinates | Free assignment | A assignment | M assignment | Original joint after projection |
|---|---:|---:|---:|---:|
| Free |0 → 82|0 → 82|0 → 81|82|
| A |95 → 101|96 → 102|94 → 101|102|
| M |91 → 98|91 → 98|91 → 98|98|

At Free's fixed addresses, Free satisfied 7,856 of 10,095 transferred reference seams after projection. A satisfied 8,718 at the same addresses, and M satisfied 8,635. Changing the coordinate model and its inputs together accounts for the 862-seam comparison with Free. The matched A versus M comparison changes the inputs alone, gaining 83 seams and three complete fixed passes in that column. The final counts of correct issued programs were 103 on each initial assignment, with different matched populations.

Of A's fixed failures, two would pass on Free's assignment and one on M's. The union is three. For 111 unfamiliar contours one would pass on M's and none on Free's. Among 42 unfamiliar multigraphs none would pass on another assignment. The original geometric evaluation remains unchanged. Neither opportunity criterion for combining coordinate predictions is met.

On the 68 S364 gather cases, all three drawings passed jointly on three. On the 23 S365 correction cases and the nested eighteen misses, no drawing passed the fixed check under any assignment with the original Aligned instructions. We next [change the numerical instruction at drawing time](early-gather-transfer.md) on those 23.

## Reproduction

Use the [S366 environment](gather-motion-screen-results.md#reproduction) and the S349 drawings and independent grades. The eight-case pilot and 500-case replay reproduced receipts 29c7b860 and 984ee0a1.

```bash
stages drawing_assignment_cross "$star" "$paired" "$refs"
run drawing_assignment_cross "$star" "$paired" "$refs" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_drawing_cross_tables.py
```
