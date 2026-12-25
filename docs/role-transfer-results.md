# S233. Two assignments usually agree on the excess gathers they can both check

[Protocol](role-transfer.md) · [Code](../experiments/structure/role_transfer.py) · [Selected sites](../reports/role_transfer_sites.csv) · [All matched sites](../reports/role_transfer_totals.csv) · [Decision](../reports/role_transfer_gate.csv)

We revisited [S221](projected-match-cross-results.md) at the original generated stitch indices. The geometric evaluator transfers instructions to matched edges. A second check uses the signed sewn order fixed before construction in [S223](plan-matched-exchange-results.md). This check requires a compatible order for the entire drawing. It distinguishes gather from non-gather and retains the donor. Both checks use the same underlying program annotations. Their agreement tests the assignment, without establishing physical ground truth.

## Where the two T2 decisions differed

| Geometric transfer and failure | Sites | No signed map | Signed non-gather | Signed gather with original donor | Signed gather with opposite donor | CE correct role |
|---|---:|---:|---:|---:|---:|---:|
| Predicted gathered a plain seam |21|15|6|0|0|7|
| Predicted gathered an ease seam |52|20|31|0|1|9|
| Both error types |73|35|37|0|1|16|
| Equal missed a useful gather |66|12|0|54|0|66|

On 37 of the 38 excess gathers that admit a signed check, this second map also called for a non-gather. In the remaining case it called for gathering in the opposite direction. Neither map supports the original directed request in these 38 cases. We cannot extend the comparison to the other 35.

Even when both drawings produced identical geometric assignments across all stitches, 41 extra gathers remained. Of these, 26 had a signed non-gather, one had the opposite donor and 14 lacked a signed map. These counts condition on a T2 disagreement. They cannot estimate error rates on all images.

The [CE reader](paired-role-results.md) removed 16 of 73 extra gathers. It reversed three more, leaving an incorrect gather in each. It preserved all 66 correct donor choices where Equal lost. These are checks of role decisions with the reference transfer held fixed. The 66 do not measure amount accuracy.

## Every matched site on the original drawings

On 500 designs, 10,158 of 13,992 generated stitch pairs had a geometric match. The other 3,834 include 1,267 original gather requests and 1,252 CE gather requests. We excluded unmatched addresses from local role counts and required every generated address to have a match for complete role recovery. Plain and ease share the non-gather label. A correct direction need not have a correct ratio.

| Reader | False gather | Missed gather | Wrong donor | Correct matched roles | Complete directed drawings |
|---|---:|---:|---:|---:|---:|
| Original |213|265|37|9,643|165|
| CE |193|182|54|9,729|173|

Among 1,262 matched reference gathers, the number of omissions fell by 83 while donor errors grew by 17. Across all matched roles CE repaired 194 mistakes and introduced 108. On the 301 compatible designs false gathers fell from 100 to 75, while on the 199 incompatible designs they rose from 113 to 118. All eight net gains in complete directed drawings occurred in the compatible group. These totals differ from S224, which used a signed assignment instead of the original geometric transfer.

The strongest improvement concerned missed gathers. CE did not remove the required half of the selected excess gathers. Keep the original drawing policy. This comparison cannot predict the change in T2 after redrawing and reassignment.

## Replay

Use the [server paths](sewn-spacing-replay.md) with S219, S221, S223 and the S224 blind reader archive complete. The script verifies the sealed inputs, reconstructs the original checked seams and requires all previously recorded failure categories and self-checks to match.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_role_transfer.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.role_transfer "$star"
python -B -m pytest -q -p no:cacheprovider tests/test_role_transfer_reports.py
```

For comparison with published results append `--published` to the module command. Pilot `c34f38a6`, full `4f2f030f`.
