# A fallback rule changes the ranking of the feedback policies

We replayed both policies on all 500 development inputs with the [original checker and assignments](t2-reversal.md). Feedback passed T2 on 173 designs and Equality on 227. The difference reverses when we require a complete initial match. The methods share an image-predicted stitch stream. Changing the generated coordinates can change the independent assignment.

| Initial coverage | Images | Feedback T2 | Equality T2 | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| Neither complete | 308 | 56 | 124 | 6 | 74 |
| Only Equality complete | 9 | 0 | 0 | 0 | 0 |
| Only Feedback complete | 5 | 0 | 3 | 0 | 3 |
| Both complete | 178 | 117 | 100 | 25 | 8 |
| All | 500 | 173 | 227 | 31 | 85 |

Of the 85 losses, 44 failed only on unmatched joins checked as equal, 17 only on matched joins and 24 on both. Of the 31 gains, all 31 Equality drawings failed on matched joins alone. No discordant case had structural failure or missing checks. Among 309 identical initial assignments, 23 of 38 losses were solely due to the fallback. A stitch can be unmatched even when the two assignments are identical.

For sensitivity only, ignore failures confined to the unmatched equality fallback, retaining the requirement for a matched pair and complete checking. This yields 237 versus 228, with 51 gains and 42 losses. This change also affects designs where both failed. It does not validate an unmatched join. Requiring complete initial pairing instead gives 117 versus 100, and independent verification gives 114 versus 96. All published T2 counts remain unchanged.

A majority of the observed losses involved the fallback alone. Prioritize correspondence in generation. First check how sensitive the separate 8B development comparison is to this scoring convention. The two experiments have different generators and cannot be pooled.

[Paired results](../reports/reversal_pairs.csv) · [Losses](../reports/reversal_losses.csv). The same-assignment row overlaps the four completeness strata. With the [feedback results](closure-feedback-results.md) sealed, run the following on one CPU thread.

```bash
audit=(nice -n19 "$py" -B scripts/t2_reversal.py "$root")
"${audit[@]}" --first
"${audit[@]}"
"${audit[@]}" --published
```
