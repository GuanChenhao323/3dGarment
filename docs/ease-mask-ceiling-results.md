# Selective use of predicted ease

The [registered search](ease-mask-ceiling.md) found no success unique to a mixed choice of intervals and upper bounds. The figures below count designs out of all 500 development images. Each cell gives the interval baseline, then the union of both whole-design settings, then the maximum with individual switches. Each maximum allows a separate choice after scoring against the reference.

| Drawing and reader | Verified | Verified with amount check | Joint | Joint with amount check |
| --- | --- | --- | --- | --- |
| Geometry Procedure | 76 / 76 / 76 | 73 / 74 / 74 | 63 / 63 / 63 | 62 / 63 / 63 |
| Program Procedure | 73 / 73 / 73 | 69 / 69 / 69 | 58 / 58 / 58 | 58 / 58 / 58 |
| Program Emitted | 76 / 76 / 76 | 69 / 69 / 69 | 64 / 64 / 64 | 63 / 63 / 63 |

The [additional test](ease-semantics-results.md) requires agreement within 3 mm on matched reference ease seams with explicit coefficient pairs. Joint success also requires every original instruction to be recovered and obeyed. On Geometry Procedure the whole-design upper-bound setting can rescue one additional case for each stricter metric. Applying it uniformly also loses cases. No learned selection performance follows from the unions.

## Search accounting

Of 141, 126 and 126 complete matches, 69, 60 and 50 had at least two predicted ease operations. Respectively 44, 37 and 27 required further search. The others either had no mixed choice or already attained every feasible binary success indicator. A switch cannot complete the initial pairing or change the recovered instructions.

All 16,956 remaining mixed choices were tested across the three arms. Of these, 15,519 gave coordinates identical to a previous solution on the same program. Among the rest, 1,307 failed the independent directed check and 118 failed the additional amount check when only stricter outcomes remained. The full evaluator added no new success on the remaining 12. There were no numerical failures or new witnesses to replay. Counts pool attempts across arms and are not independent observations.

We stop work on a binary activation selector for this 8B output. The experiment fixes the predicted type, donor, number, initialization, local solver and 10 mm per-vertex budget. A different instruction or intermediate numerical target falls outside this search.

[Endpoint counts](../reports/ease_mask_ceiling.csv) · [Search accounting](../reports/ease_mask_search.csv)

## Reproduction

After the [two whole-design runs](ease-endpoint-results.md), use the same development environment and private archives. Run with `--first`, then without the flag and finally with `--published` to validate the stored records and regenerate both tables for comparison.

```bash
nice -n19 "$py" -B scripts/ease_mask_ceiling.py "$star" "$validation" "$addresses" "$refs"
```
