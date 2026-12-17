# A better selector can add at most six joint successes

On the [same 500 autonomous Free drawings](typed-transfer-results.md), the first Typed fit reached 76 joint successes. Searching **every compatible instruction vector in the training dictionary** raised the ceiling to 82. All six additional cases were in groups of repeated generated structures. In each, Typed had missed at least one operation type. This is an oracle bound for a fixed dictionary, solver and set of generated drawings.

| Requirement | All 500 | Among 100 privileged successes |
|---|---:|---:|
| All predicted and reference stitches matched | 181 | 100 |
| Every bundle admits the correct operation types | 179 | 100 |
| Every bundle also admits the correct directions | 174 | 100 |
| A program also recovers every request within 3 mm | 102 | 82 |
| A program also passes joint execution | 82 | 82 |
| First Typed fit passes joint execution | 76 | 76 |

[Protocol](program-capacity.md) · [Request counts](../reports/program_capacity.csv) · [Execution counts](../reports/program_ceiling.csv). We evaluated independent seam choices too. The three dictionary counts were identical to those for whole bundles. In the 102 drawings with compatible programs there was exactly one compatible vector combination per drawing. No enumeration cap was reached. We reused 96 identical drawing and program results and executed the six remaining combinations. All 102 decoded back to the stored predictions or checked witnesses. The 20 compatible programs that did not pass joint verification show the distinction between specifying the request and executing it.

## Where the dictionary fails

After fixing type and side, we allowed either each ease amount or each gather ratio to take its reference value. We searched training vectors again, retaining the numerical test on all other seams. This is a request-level relaxation. No substituted number enters a blind prediction.

| Numbers that must be freed | Among 72 numerical failures | Among 18 excluded privileged successes |
|---|---:|---:|
| Ease alone suffices | 19 | 8 |
| Gather alone suffices | 45 | 9 |
| Both required | 8 | 1 |

There were no cases in which either intervention alone would suffice interchangeably. The most common dictionary failure in the full sample is a gather amount. Among the designs known to pass the privileged projection, ease amounts are almost as important. We therefore retain both numerical types in the [next representation test](amount-resolution.md). The result is an upper bound conditional on fixed generated addresses. We did not assume that using reference operations always maximizes verification.

## Replay

Use the [private paths](typed-links-results.md#replay) and the [exchange predictions](program-exchange.md). On new archives run both stages in sequence. The last two calls verify existing records.

```bash
twice scripts/program_capacity.py "$star" "$paired" "$refs"
twice scripts/execute_program_capacity.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/program_capacity.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/execute_program_capacity.py "$star" "$paired" "$refs" --published
```
