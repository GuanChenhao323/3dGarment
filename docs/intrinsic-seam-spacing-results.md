# A seam can have the right length at the wrong location

[Protocol](intrinsic-seam-spacing.md) · [Panel alignment](../reports/rigid_alignment.csv) · [Distance obstructions](../reports/intrinsic_spacing.csv) · [Decision](../reports/spacing_decision.csv)

For every solved drawing we held the S201 signed correspondence fixed. First align the polygon centroids. Then replace these translations with the best translation of the sewn endpoints alone. Finally allow one proper planar rotation and translation per panel. The closed-form rigid fit agreed with a singular-value computation. Median RMS errors are in mm. Percentages are medians of within-drawing reductions in squared error from the original alignment.

| Drawings | n | Outline center | Sewn center | Rigid fit | Removed by rigid fit | Proven impossible at 20 mm | Between edges only, no single chord violation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Signed graph matches |301|35.48|30.27|29.57|24.7%|272|21|
| Diagnostic Joint successes |109|24.96|21.25|20.30|31.1%|84|17|
| Original signed Joint |87|18.97|15.07|14.69|33.6%|63|17|
| Merged only |10|81.80|68.56|65.65|12.1%|9|0|
| Additional 12 |12|45.10|34.29|32.40|43.3%|12|0|
| Unfamiliar contour matches |29|57.35|48.60|45.96|27.2%|29|0|
| Novel panel graph matches |4|68.74|54.53|53.68|45.5%|4|0|

Two points each within 20 mm must have a separation within 40 mm of the reference separation by the triangle inequality. This applies to chord midpoints as well. A panel whose minimum RMS exceeds 20 mm is independently impossible. Take the union. Of 109 diagnostic successes, 84 were excluded and 11 remain unresolved. Fourteen have a witness under at least one alignment, including thirteen under the least-squares rigid fit. Testing the maximum distance only at the least-squares fit would miss a witness.

Among those 109 designs, 67 violate the necessary condition even on an individual sewn chord. Another 17 violate it between distinct sewn edges while passing the single-chord screen. These seventeen were all among the original 87 successes. A distance between two edges within a panel measures a different property from the relation between two edges being sewn together. This motivates [paired distance supervision](sewn-spacing-training.md). Any evidence here applies to these fixed addresses and the diagnostic threshold. We have not ruled out a different isomorphism combined with rotations.

Run `python -B -m experiments.structure.intrinsic_seam_spacing ROOT PAIRED REFS` with the [S202 paths](vector-location-scale-results.md). Add `--published` for replay. Code 298901f0, first eight `52970836e2a7c378caa60f0aad2c30b1cc4f8d4e728058da5bb2d56e432de10d`, all `0e9b2f20ee2586a09bf6f1e43817ac92e2dca0992862b3d59906b426b4843547`.
