# S214. Can selection among the existing numbers recover a complete program?

[S212](amount-stratum-results.md) found 13 additional combined passes on the separated designs by correcting amounts at already correct sites. The supplementary Projected estimates reduced mean error against Geometry but lost 3 mm hits in the primary group. Before reading Cells scores, we ask whether any policy restricted to the available numbers could cover enough whole designs to justify learning a selection policy. This extends the [earlier hull diagnostic](amount-hull.md) to the current generated pairs and the designs that actually gained when amounts were corrected.

## Frozen prediction sets

Use all 500 images in the sealed cell and projected archives and the original signed map. Keep all missing and incorrect sites as failures. On each design with complete gather sites and donors, test these nested candidate sets.

1. Original, Fixed 1.10, directed Lookup and local Geometry.
2. The same four plus Image from Cells and Image from Projected. Exclude both rotated controls.

Report separately the 296 separated images, the 70 with correct sites and donors among those 296, and the 13 S212 amount-only combined gains. The last subset is selected using reference outcomes and can only explain which designs were reachable.

## What selection can achieve

For true ratio r and receiving length y, acceptable numbers are exactly those with absolute difference from r at most 3r/y. If y is zero all valid positive candidates pass this amount check. Compare three privileges.

* One candidate source for the entire design.
* Independent choice of an existing value on each gather.
* Independent choice anywhere between the smallest and largest available value at each gather.

A drawing passes only if the chosen amounts work on **every** gather. Report the number of gathers outside the final interval and whether the required value lies above or below it. Verify the six individual counts and the S212 identities before interpreting results. These tests use answers and cannot give a generator score. Even attaining these numbers would not ensure that closure preserves a passing cut.

If exact selection covers at least seven of the 13 gains and at least ten separated programs in total, prioritize selection. Otherwise if the interval covers both thresholds, test continuous interpolation. If neither passes, existing point estimates do not bracket enough required amounts. Do not train a gate over them. Seek new amounts and use the outside-interval counts to identify which side needs more coverage. The thresholds concern this development decision only.
