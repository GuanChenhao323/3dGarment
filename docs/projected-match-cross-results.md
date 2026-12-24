# S221. The losing drawings satisfied their own requests at every failed matched seam

[Design](projected-match-cross.md) · [Crossing](../experiments/structure/projected_match_cross.py) · [Design counts](../reports/projected_cross_cases.csv) · [Seam counts](../reports/projected_cross_seams.csv) · [Decision](../reports/projected_cross_gate.csv)

We examined the 114 images on which Predicted and Equal gave different T2 decisions. For each failed matched seam we kept the losing arm's reference transfer and substituted the winning drawing's final coordinates on the same generated stitch. We also applied the losing arm's own command to its own final lengths. T2 retained its original warnings and thresholds in the crossing. The self-check used a directed 3 mm seam-line residual.

## Drawing and assignment

| Losing arm | T2 losses | With matched failures | Other coordinates suffice for every matched failure | Need a transfer change for some | Need it for all | All matched failures satisfy own commands |
|---|---:|---:|---:|---:|---:|---:|
| Predicted |81|42|23|2|17|42|
| Equal |33|33|33|0|0|33|

These are garment counts. Passing every crossed local check does not imply that an entire drawing would pass with the other transfer. In particular 39 Predicted losses in the [fallback decomposition](projected-fallback-results.md) had no failed matched seam. They enter the losses column only.

## Which operations failed?

| Failing arm | Executed command versus transferred target | Failed seams | Different address or no match on other arm | Still fail after swapping coordinates |
|---|---|---:|---:|---:|
| Predicted | Gather on plain |21|7|0|
| Predicted | Gather on ease |52|7|0|
| Predicted | Equality on gather |1|1|1|
| Predicted | Opposite donor |4|4|4|
| Predicted | Same donor, different ratio |38|38|38|
| Equal | Equality on gather |66|0|0|

All 116 Predicted and 66 Equal failures met the request used to construct the losing drawing. On 73 Predicted failures the model requested gathering on a seam graded as plain or ease. Equal's coordinates satisfied all 73 under the original transfer. On the remaining 43, Equal's coordinates still failed the original gather request. Equal had no match for any of these 43 and passed the fallback equality check. This local dependence on reassignment accounts for every failed ratio change in this comparison. It does not show that the model inferred the correct amount.

On images with identical initial assignments, Predicted lost 37 times. Fourteen of the 37 had matched errors, totaling nine extra gathers on plain seams and 32 on ease seams. These 41 failures cannot be attributed to different address assignments. All 33 Equal losses had identical assignments and all 66 failed matched seams in them called for gathering.

## Decision and replay

Only 19 of the 42 Predicted losses with matched errors required a change of transfer for at least one such error. All 42 obeyed every local command on the implicated seams. Prioritize operation selection under the available input. These discordances are selected by the two T2 outcomes, so the ratio of extra gathers to useful gathers here is not a population error rate.

Use the [server environment](sewn-spacing-replay.md) with S219 complete. The script verifies the source receipt, replays outcomes on the discordant designs and retains all 500 ranks. The first eight and full receipts begin with `84082bd5` and `92c139b4`. Add `--published` for existing records.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_projected_match_cross.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.projected_match_cross "$star"
python -B -m pytest -q -p no:cacheprovider tests/test_projected_match_cross_reports.py
```
