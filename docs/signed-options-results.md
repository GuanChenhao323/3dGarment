# A different classifier alone cannot recover the missing programs

On the [49 exact-structure misses](signed-lengths-results.md), the generated program recovered all operation families in 28 designs. We searched the frozen training dictionary for the same generated bundles. For each column a single signed correspondence must support the whole design. Family and side include equality, ease and gather with their directed operands. The final column additionally checks all numerical requests at 3 mm.

| Designs | Source | Family | Also direction | Also amount |
| --- | --- | ---: | ---: | ---: |
| 177 exact | Typed | 126 | 121 | 70 |
| | Mode | 102 | 98 | 65 |
| | Any trained vector | 175 | 172 | 76 |
| 49 misses | Typed | 28 | 27 | 9 |
| | Mode | 22 | 21 | 8 |
| | Any trained vector | 48 | 48 | 9 |
| 21 family errors among misses | Mode | 4 | 4 | 0 |
| | Any trained vector | 20 | 20 | 0 |

The independent per-stitch relaxation gave identical totals throughout. It retains the same list of numerical choices. In the 21 family errors, allowing only one confusion at a time resolved 12 by ignoring the distinction between ease and gather, four by ignoring equality versus gather, and one by ignoring equality versus ease. Four designs needed more than one confusion. None had multiple qualifying single-confusion explanations.

Mode recovered four family errors among the 49 and lost ten other family successes. The full reference-assisted search found 20 alternatives with the right family and side among 21 failures. Their numerical coverage was zero. This result rules out a complete recovery on those 21 through reselection in this dictionary on the fixed generated structure. Each trained vector uses one median log amount per operation. The [next test](signed-amounts.md) checks the cost of that compression. No reference-chosen program enters the independent results.

[Protocol](signed-options.md) · [All counts](../reports/signed_options.csv) · [Decision](../reports/signed_options_decision.csv)

## Replay

Use the [private paths](typed-links-results.md#replay) and the sealed [signed-length records](signed-lengths-results.md#replay).

```bash
twice scripts/signed_options.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/signed_options.py "$star" "$paired" "$refs" --published
```
