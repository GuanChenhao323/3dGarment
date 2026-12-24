# Concentration of the protection effect

[Protocol](protection-groups.md) · [42 comparisons](../reports/protection_groups.csv) · [Decision](../reports/protection_decision.csv)

On the same 500 images, all contrasts reproduce the image counts and means in [S191](protect-raw-results.md). The intervals below resample whole groups. Counts are per image and the final two rows are percentage points.

| Difference | Estimate | 325 contours | 262 sewn orders |
|---|---:|---:|---:|
| Least minus connected, Emitted new failures | −.052 | [−.091, −.021] | [−.094, −.021] |
| Least minus connected, Emitted net repairs | +.046 | [.013, .086] | [.013, .089] |
| Protected Emitted minus Procedure, net repairs | +.068 | [−.020, .142] | [−.021, .143] |
| Protected Emitted minus Procedure, Verified | +.60 | [−.42, 2.00] | [−.39, 2.06] |
| Protected Emitted minus Procedure, Joint | +1.20 | [.22, 2.38] | [0, 2.83] |

The reduction of 26 new failures involved ten distinct groups under each partition. Removing any single group leaves at least 22 fewer failures and at least 19 additional net repairs. Weighting each sewn order equally gives −.087 and +.086 per image respectively. Carry Least to the [Geometry transfer test](protection-transfer.md).

Only two groups had a net gain in Verified under Emitted primary in each partition. Deleting one removes the entire net gain. Four of the six additional Joint successes came from one sewn order. Equal weighting of sewn orders shrinks the Joint contrast from 1.20 to .10 percentage points. The evidence does not resolve the whole-drawing comparison.

Reproduce with `python -B -m experiments.structure.protection_groups "$val" "$addr" "$refs" "$star" --published` in the private S191 environment. In the aggregate CSV, signed means, bounds and totals ending in ppm or micro are scaled by one million. Group extrema and deletion totals use native counts or mm. Positive means a higher value, including for new failures.
