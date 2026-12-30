# S355. Changing only the numbers cannot rescue Joint on the fourteen new external graphs

[Design](layout-scale-reach.md) · [Counts](../reports/layout_scale_reach.csv) · [S354 dictionary](contact-dictionary-results.md)

The full dictionary could express eleven programs with new external connections if given the required relations and a shared scale per bundle. We now hold every generated stitch address fixed. We compare three choices for the same Joint layout. Emitted reads its original instructions. Mode selects the most common refinement in training. A uses the [image-conditioned count reader](learn-command-totals-results.md). For each, we test all instructions simultaneously under a single signed correspondence. We keep a gather at its 1.1 lower limit distinct from the class of larger gathers. Variable entries in one panel pair may share one training-range scale. The test gives that scale access to the reference.

| Cohort and command source | Designs | No signed order | No role option | No shared value with any option | Change role option | Amount alone | Already complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| All, Emitted |500|164|15|11|102|91|117|
| All, Mode |500|164|15|11|143|55|112|
| All, A |500|164|15|11|94|94|122|
| Unfamiliar multigraphs, A |42|35|0|1|4|1|1|
| New external connections, A |14|12|0|0|2|0|0|

Each row partitions the full denominator. A change of role option permits different numbers as well. A role option includes the gather class. A successful amount-only correction keeps the selected role vector, changes at least one number and retains the addresses. The test does not require feasible coordinates. Both 94s in the third row are counts of distinct, disjoint categories.

On all fourteen new external graphs, Emitted and Mode gave the same failure partition as A. Twelve lacked the correct signed order. On the other two, the fixed addresses allow directed instructions and a compatible shared scale but all three readers missed the operation types. No training median on any allowed layout passes on those fourteen. A new model for numerical prediction alone cannot improve their complete-program count on the current layouts.

On all 500 inputs, using the continuous values with access to reference declarations raises A's signed program ceiling from 122 to 216. Allowing alternative role vectors on each generated bundle raises the ceiling to 310. The [projection analysis](simultaneous-transfer-results.md) separately tests movement and verification. These ceilings cannot be added to the joint score.

## Reproduction

Use [S354](contact-dictionary-results.md#reproduction), the [S345 inputs](simultaneous-transfer-results.md#reproduction) and the archived [axis bounds](ordered-amounts-results.md). Run with the private training data and references on the server.

```bash
set -e
for flag in "" "--published" "--full" "--full --published"; do
  python -m experiments.structure.layout_scale_reach "$star" "$paired" "$refs" "$data" $flag
done
python -m pytest -q tests/test_layout_scale*.py
```

Implementation cbfb5739 produced c2d5b663 and dc443aa4. Tests in e2085613 check the six-way decomposition and reconcile the earlier command and menu scores.
