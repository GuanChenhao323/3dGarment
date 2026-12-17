# Independent and structural failures on the same designs

The [cross-check](cone-field-audit.md) joined the [structural diagnosis](cone-allocation-results.md#structural-diagnosis) and independent scores by sealed input hashes. Of 18 lost independent verifications, 17 also lost a structural length pass. Three further structural losses did not change verification. The one gain in independent verification and joint success changed from incomplete to complete initial correspondence. [Overlap counts](../reports/cone_overlap.csv).

| Violation on a changed early ease target | Necessary under all admissible Erase witnesses | At the independent reference correspondence |
|---|---:|---:|
| Equality required | 5 | 5 |
| Wrong donor only | 7 | 5 |
| Wrong upper bound only | 7 | 7 |
| Both donor and upper bound errors on the design | 1 | 1 |
| Total | 20 | 18 |

Columns refer to different tests. In the same garment, different correspondences can also change the error class. Every independent loss had at least one violated reference length at a changed ease goal. This localizes the errors without attributing a causal effect to any one edge.

## Fixed geometry field substitution

The 114 independently verified Erase designs all passed their own programs. Only 90 recovered all reference instructions. Replace selected fields with reference values on these fixed solutions, retaining the other 386 designs as failures. The full replacement is a privileged ceiling conditional on the geometry. [All 16 combinations](../reports/cone_fields.csv).

| Replaced fields | Mask | Joint successes out of 500 | Gains |
|---|---:|---:|---:|
| None | 0 | 90 | 0 |
| Plain versus ease, including the request on a type error | 1 | 97 | 7 |
| Donor where both call ease | 2 | 91 | 1 |
| Cap where both call ease | 4 | 101 | 11 |
| Gather related | 8 | 90 | 0 |
| Type and cap | 5 | 108 | 18 |
| Donor and cap | 6 | 107 | 17 |
| All | 15 | 114 | 24 |

No single field recovers half the 24 missing programs. Under the registered tie break, type and cap recover the most among two-field interventions. Only seven unseen designs were verified, and all seven already passed jointly. No change to these fields alone can recover another unseen design on the fixed drawings.

```bash
test=(nice -n19 "$py" -B scripts/cone_fields.py "$root" "$paired" "$refs")
"${test[@]}" --first
"${test[@]}"
"${test[@]}" --published
```
