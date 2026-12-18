# A common ease refinement recovers three Prior designs

The [comparison](generated-ease-margin.md) kept the same 500 development images, generated boundaries, original projections, rule choices and 10 mm total L1 allowance. A single guarded update aimed for 0.99 mm on predicted ease seams. It saw no reference rules. We retained the original evaluation thresholds, direction checks, initial correspondence and independent rematching.

| Drawing and instruction source | Refined designs | Own ease seams above 1 mm | T2 | Verified | Joint | Mean IoU after | Stitch F1 after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry, Procedure | 81 | 316 → 145 | 109 → 112 | 76 → 79 | 63 → 65 | .68006 | .62665 |
| Program, Procedure | 73 | 292 → 134 | 104 → 106 | 73 → 75 | 58 → 60 | .67183 | .60990 |
| Program, Emitted | 57 | 270 → 143 | 108 → 109 | 76 → 77 | 64 → 64 | .67106 | .61004 |
| Program, Prior | 63 | 274 → 139 | 105 → 110 | 72 → 75 | 62 → 65 | .67131 | .60878 |

Every increase in the T2, verified and joint columns came without losing any previous successes on that same policy. The numbers of designs with cutting failures stayed at 28, 30, 38 and 32. The 26 rejected Geometry and 32 rejected Program generations counted as failures. Independently failing rematched seams changed from 1,141 to 1,135, 1,048 to 1,049, 1,079 to 1,075 and 1,067 to 1,062 respectively. Counts on rematched seams alone are sensitive to match coverage.

The [prior substitution](program-number-results.md) originally recovered four additional instruction sets without verifying any of the four designs. All four now passed T2 and three passed jointly. The two joint successes lost in the substitution remained lost. In both of these subgroups Prior satisfied the tighter ease bound after the step. The check on its own ease instructions cannot stand in for independent verification.

Both Procedure arms and Prior passed the within-policy gate. Emitted gained no joint successes. Prior gained one joint success relative to refined Emitted but had two fewer verifications, a lower stitch F1 and fewer verified designs than Geometry with Procedure. It failed the rule for reconsideration. Use the step as a common solver control. The development comparison provides no reason to change the reserved experiment.

## Reproduction

Use the [prior execution archives](program-number-results.md#reproduction) in the same CPU environment. Complete the first command with `--first` and again without it, then do the same for the second. The eight pilot records must reproduce on the complete pass. Run the second with `--published` to verify the [scores](../reports/generated_ease_scores.csv), [paired differences](../reports/generated_ease_changes.csv) and [decisions](../reports/generated_ease_decision.csv).

```bash
nice -n19 "$py" -B scripts/refine_generated_ease.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/grade_generated_ease.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
```

IoU and F1 in the tables are sums in parts per million. For a mean, divide by the design count and one million. Higher and lower count designs with a positive or negative change, including for measures where smaller is preferable. The two small subgroups are post hoc. The [run log](../reports/daily/2026-12-18.md) identifies the private archives.
