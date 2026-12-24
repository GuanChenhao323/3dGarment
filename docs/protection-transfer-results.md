# Does the safeguard transfer to another generator?

[Protocol](protection-transfer.md) · [Totals](../reports/transfer_protect_scores.csv) · [Paired differences](../reports/transfer_protect_pairs.csv) · [Grouped intervals](../reports/transfer_protect_groups.csv) · [Decision](../reports/transfer_protect_gate.csv)

**Yes for local repair with the model as primary.** A Geometry adapter created all panels and stitches from each image. The Program adapter saw the image a second time to complete this exact prefix with instructions. Both reader orders receive this continuation and the same training lookup. The 500 inputs include 26 rejected drawings and ten further drawings with no independent match. Of the accepted drawings, 141 had complete initial correspondence. The graded outputs cover 7,823 independent initial matches. This is transfer across generators on the same development designs.

| Primary | Policy | T2 | Verified | Joint | Cut failures | Fixed | Broken | Net | Excess removed (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued | Full |114|78|69|42|362|155|207|4973|
| Continued | Connected |114|78|69|14|318|77|241|3912|
| Continued | Least |114|78|69|14|307|38|269|4020|
| Procedure | Full |109|76|63|28|275|53|222|1207|
| Procedure | Connected |109|76|63|15|259|41|218|1487|
| Procedure | Least |109|76|63|15|256|40|216|1503|

## Effect of the final safeguard

On Continued, Least changed 33 connected drawings. Directed failures fell by 39 across 13 images. Eleven fewer stitches were repaired. Net repairs rose by 28, with 13 images gaining and five losing. The mean change per image was +.056 [.006, .114]. Resampling the 262 sewn orders gave [.004, .122]. Removing any single order left at least 20 net gains. The excess reduction increased by 108 mm overall, with a mean difference of .216 mm per image [−.218, .683]. There were no vetoes at the final safeguard and no changes to any Verified or Joint decision. Compared with full projection, Continued gained and lost one T2 pass.

On Procedure, the safeguard changed nine drawings, giving up three repairs to prevent one new failure. It lost two net repairs. Transfer depends on which reader supplies the instructions. The combined policy cannot be assumed to improve every source.

## Which source should be primary?

Under Least, Continued gained five Verified cases and lost three. It gained seven Joint cases and lost one. Both differences already existed under full projection. Grouping by sewn order gives 95% intervals of [−.40, 1.44] and [0, 2.84] percentage points respectively. The Joint difference has positive net gains in only two sewn-order groups. Continued gained .106 net repairs per image [.041, .174] under sewn-order resampling. Mean IoU and stitch F1 were .680061 and .627800 against .680326 and .628427. Continued met the point criteria, but neither reader met the whole-drawing robustness criterion.

## Replay

Use the same private roots as [S191](protect-raw-results.md). The directory in `bridge` contains the earlier answers and audit in separate subdirectories. The first command uses answers only. Add `--published` to each command to compare against sealed decisions and the published tables.

```sh
python -B -m experiments.structure.protection_transfer "$val" "$addr" "$bridge/answers" "$star"
python -B -m experiments.structure.grade_protection_transfer "$val" "$addr" "$bridge" "$refs" "$star"
```
