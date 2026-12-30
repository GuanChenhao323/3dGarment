# S371. Which substitutions could repair the whole command list?

[Protocol](command-error-classes.md) · [Aggregate counts](../reports/command_misses.csv) · [Directed errors](../reports/command_errors.csv) · [Decision](../reports/command_error_gate.csv)

For each rooted mapping of a connected component, record the number of incorrect stitches and the set of error classes. To test an allowed set, discard mappings containing any other error. Take the smallest remaining cost per component pair and solve the assignment between components. This uses a consistent map across all seams. Prohibiting one class tests necessity. Allowing only that class tests sufficiency. The same design can have several sufficient classes under different symmetries. A substitution also corrects any associated donor or value on that stitch. These are privileged diagnostic corrections.

Of 500 images, 336 had the right signed order, 234 also recovered every operation type, 217 also recovered each donor side and 122 recovered all values. The 214 signed failures required at least 1,527 stitch corrections in aggregate. Only nine were one stitch away. A single error class could explain 119 failures, with 18 admitting multiple such explanations. Separately, of the 119 failures of type or donor, 41 had a complete independent geometric match. On 111 unfamiliar contours these numbers were 23 and four. On 42 unfamiliar graphs they were five and one.

| Predicted → required | Unavoidable | Sufficient by itself | Same repair possible at fixed addresses |
|---|---:|---:|---:|
| Equal → ease |14|5|3|
| Equal → gather |23|1|0|
| Ease → equal |17|7|5|
| Ease → gather |29|5|1|
| Gather → equal |23|2|0|
| Gather → ease |38|4|0|

Type errors were present on 102 signed designs. Only 24 could be resolved by one directed substitution class. Among the 29 with a complete geometric match, ten admitted the same single-class correction under both criteria. No directed substitution met the registered thresholds. The training mode projected onto the Aligned drawing did not pass jointly on any of the ten. For numerical gather failures the corresponding counts were 82 signed opportunities and 43 in common with geometric transfer. Here each stitch could receive an arbitrary reference value. The narrower [S365 intervention](gather-menu-transfer-results.md) required a common available menu option per bundle on Free.

This overlap does not identify a causal effect of the predicted operations on contour matching. We [test the pose of individual panels](panel-rotation-transfer.md) before attempting a new classifier.

## Reproduction

Use the [S368 environment](early-gather-transfer-results.md#reproduction), the S363 and S349 archives and the S356 shell helpers.

```bash
stages command_error_classes "$star" "$paired" "$refs"
run command_error_classes "$star" "$paired" "$refs" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_command_error*.py
```

The eight-case pilot and full receipts start b6a40b19 and bf45d7de. A full replay reproduced all rows. Tests compare assignment with direct enumeration under all 64 allowed sets of directed type substitutions on a small example.
