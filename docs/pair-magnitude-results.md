# Supplying a separate size for each seam improves placement when the ratio is known

[Protocol](pair-magnitude.md) · [Replay](pair-magnitude-replay.md) · [Counts](../reports/pair_magnitude_counts.csv) · [Paired differences](../reports/pair_magnitude_pairs.csv) · [Decision](../reports/pair_magnitude_gate.csv)

![Directions and magnitudes of the two requested lengths](../paper/pair_magnitude.svg)

## What changes on the same 296 images?

Each image has at least one target gather whose 3 mm acceptance interval is disjoint from the interval for 1.10 at the target receiving length. The generated signed order matched for 143. All 153 other images count as failures in every arm. With the original image predictions, 22 drawings passed the location test and only one passed cutting, location and all independent length checks together. Substituting the reference ratios and donor sides raised the length count from 2 to 106 and the combined count from 1 to 24.

With those directions fixed, supplying one reference norm per seam raised the location count from 30 to 67. Combined passes rose from 24 to 49. Scaling all the norms by a single fitted factor gave 31 and 28 respectively. These are paired changes on the original signed correspondence before final projection.

| Combined, left versus right | Gains / losses | Difference in percentage points | 95% interval by image | 95% interval by signed order |
|---|---:|---:|---:|---:|
| Direction vs Predicted | 23 / 0 | 7.77 | 5.07 to 10.81 | 3.42 to 12.11 |
| Magnitude vs Predicted | 1 / 0 | 0.34 | 0.00 to 1.01 | 0.00 to 0.92 |
| Both vs Direction | 25 / 0 | 8.45 | 5.41 to 11.82 | 4.46 to 12.83 |
| Both vs Global | 22 / 1 | 7.09 | 4.05 to 10.14 | 3.80 to 10.92 |

The order bootstrap resamples 199 groups. The location comparison of Both with Direction gained 38 and lost one. Giving the correct per-seam norm alone increased location passes from 22 to 51 but left length passes at two. On this population a good size estimate has limited value without a good ratio. Substituting both quantities also reduced cut passes from 122 to 118. The next model needs to retain cut feasibility.

## Limits and decision

Across all 500, combined passes were 60 Predicted, 85 Direction, 87 Magnitude, 141 Both, 94 Global and 86 Project. Both passed 7/111 on unfamiliar contours and 0/42 on new graphs. Only four new graphs had the required signed correspondence. The drawing still must close with shared vertices, unchanged curve shapes and the original action stream. The supplied norms include seams without gathers. These results cannot tell us which norms are recoverable from an image or how often they would be useful under erroneous instructions.

Both gained 25 net over Direction and 21 over Global on the designated subset and placed more drawings within 20 mm than either control. This meets all three conditions for learning a symmetric norm for each generated pair separately from its directed instruction. Preserve the image-only predictions of partner and direction at inference and measure the new estimates against the original drawing and a matched control.

## Integrity

The corrected 500-image archive receipt is `a49f29b2619239f712c65a3c4a8eb7c0c034a9deb20fee12c7512f7e6fe9ad64`. All 500 records and three tables matched their digests. The independent verifier checked 13,992 generated pairs across the 500 images, mapped 6,452 on 301 compatible images and recomputed 77,424 scalar goals. Maximum discrepancy was 0.000331 mm or less. Neither the original nor the corrected eight-image pilot changed any goals or scores relative to the other.

[Charging all three designs with a zero reference side as failures](../reports/pair_magnitude_sensitivity.csv) changed overall combined counts to 59, 84, 87, 141, 93 and 85 in the order above. None of the three belonged to the 296. Every primary count and the decision stayed unchanged.
