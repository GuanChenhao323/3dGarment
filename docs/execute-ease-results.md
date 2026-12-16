# Do recovered ease permissions improve a solved pattern?

**Keep the original projection and attach the recovered permissions.** On 500 development images, re-executing the Interval requests from the common closed draft yielded no additional verified designs and no additional joint successes. Two designs lost T2. This meets the [predeclared stopping condition](joint-ease-execution.md).

| Policy | Verified | Joint | T2 | Repaired / newly broken seams | Mean IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|
| Separate | 115 | 60 | 181 | 56 / 6 | .740994 | .769419 |
| Attach Interval | 115 | 91 | 181 | 56 / 6 | .740994 | .769419 |
| Execute Interval | 115 | 91 | 179 | 54 / 7 | .741008 | .769349 |
| Execute ease-count control | 115 | 64 | 179 | 55 / 6 | .740996 | .769277 |
| Execute Lookup | 115 | 85 | 179 | 54 / 8 | .741029 | .769408 |
| Execute Categorical | 114 | 91 | 179 | 53 / 7 | .741008 | .769380 |

All conditions used the same 184 complete initial correspondences and 10,158 matched seams. All outputs were valid and 80 drawings per condition failed the cutting check. Repaired and newly broken counts compare each solution to the same pre-projection draft using the independent initial correspondence. The 188 changes in the Interval solver record count different serialized solutions, which can include differences other than vertex motion.

[Independent outcomes](../reports/execute_ease_scores.csv) and [paired transitions](../reports/execute_ease_pairs.csv) show that the verification and joint totals for attachment and execution agree design by design. The extra projection from the common draft left 1,199 matched seams over tolerance versus 1,196 after the original projection. The difference came from two fewer repairs and one additional break. Mean IoU changed by +.000014 and F1 by −.000070. The same seven of 111 unseen contours passed verification in these two arms.

Against the procedure with no ease predictions, Interval gained 33 joint successes and lost two. All of that gain was already present with the final coordinates held fixed. Against the matched ease-count control, Interval gained 30 joint successes and lost three, with identical geometric verification on every design. Categorical tied Interval on the joint endpoint. These comparisons isolate the preservation of declared allowances conditional on an existing gather predictor. They provide no evidence for better whole-garment geometry. The [common Free draft study](neutral-joint.md) removes inherited gather decisions.

## Reproduction

After [fixed-coordinate recovery](joint-ease-results.md), use the same study root and references. The 16-image pilot replays the original solver and geometric grades. The full run reuses an evaluated geometry only on an identical solution for the same draft, with separate self-consistency checks for changed requests.

```bash
cpu=(nice -n19 "$py" -B)
"${cpu[@]}" scripts/project_joint_ease.py "$root" --first
"${cpu[@]}" scripts/project_joint_ease.py "$root"
grade=(scripts/grade_joint_ease.py "$root" "$paired" "$refs")
"${cpu[@]}" "${grade[@]}" --first
"${cpu[@]}" "${grade[@]}"
"${cpu[@]}" "${grade[@]}" --published
```
