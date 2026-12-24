# How much error does a single garment scale explain?

[Plan](vector-location-scale.md) · [Best possible endpoint distances](../reports/location_bounds.csv) · [Per-design summaries](../reports/location_scale.csv)

Canonical rooted transition tables independently reproduced both minimum costs and the returned maps' costs for the 301 signed matches. The checks of existence of a map meeting all command tests, all directed lengths, and both together agreed on every design. Even optimizing the largest endpoint distance over **all** signed maps, only ten drawings placed every sewn endpoint within 20 mm of its target at both stages. All ten already passed the original signed Joint test. Dropping command and length requirements did not change this count.

| Subset on the 500 development images | n | Median final RMS (mm) | After fitted scale (mm) | Median squared error removed | Midpoint share | Endpoints within 20 mm | All within 20 mm after any scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| Signed graph matches |301|35.48|33.25|5.8%|61.5%|13,297 / 25,808|20|
| Original signed Joint |87|18.97|17.86|9.6%|66.4%|4,073 / 5,792|19|
| Added by merged free runs |10|81.80|80.16|8.1%|47.9%|261 / 424|0|
| Added by signed assignment alone |12|45.10|41.39|6.1%|66.3%|490 / 1,144|0|
| Unfamiliar contour matches |29|57.35|52.55|5.2%|62.0%|1,750 / 3,976|0|
| New panel graph matches |4|68.74|64.10|17.6%|75.8%|302 / 848|0|

The scale fits use target coordinates and the signed geometry assignment. The last column solves the interval intersection for a single scale per drawing at exit only. It does not require the least-squares solution to attain that maximum-distance limit. Endpoint counts pool both ends of each sewn edge, counting shared vertices with multiplicity. Median percentages use designs as units.

Writing the two endpoint discrepancies as m − d and m + d gives a sum of squared distances of 2‖m‖² + 2‖d‖². The two terms measure displacement of the midpoint and error in half the directed chord. Midpoint error dominates in both prespecified groups. Overall scale explains little even on the original signed successes. A midpoint error need not be a movable degree of freedom when seams share vertices. Test this directly by [translating a complete run](sewn-run-slide.md).

Run `python -B -m experiments.structure.vector_location_scale ROOT PAIRED REFS` with the same private inputs as [S201](vector-seam-location-results.md). Append `--published` to verify. Revision 03df87e4, first eight `771c996767dbea70b993bc68c8a0e6052bdc1dca987d2162abf2cb1edcdf190f`, full `5f56ffa58d37f3f7bb2c26c932e11d785d0ba11d8d85e5c9ce0815d9f3fe3271`.
