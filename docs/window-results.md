# Changing the decoder did not recover more complete programs

With every predicted panel, stitch, gather and final coordinate fixed, the [joint window rule](window-reader.md) changed 637 requests and recovered six more individual instructions than the original median. It recovered exactly the same 90 complete, self-compliant programs on verified designs. Both paired 95% intervals for the primary change are [0, 0] on this development sample. The sole change to whole-design self-compliance was a loss. Four designs also lost instruction agreement under the longer reference receiver. Stop this decoder study and retain the median.

| Decision | Changed stitches | Correct requests | Complete programs | Self-compliant | Joint | Joint with longer receiver check |
|---|---:|---:|---:|---:|---:|---:|
| Median | 0 | 8701 | 93 | 476 | 90 | 90 |
| Mode on same side | 263 | 8694 | 94 | 475 | 91 | 91 |
| Window on same side | 636 | 8705 | 94 | 476 | 91 | 87 |
| Window with plain fallback | 636 | 8705 | 93 | 475 | 90 | 86 |
| Joint window | 637 | 8707 | 93 | 475 | 90 | 86 |

All arms retain 114 verified geometries out of 500 and seven joint successes on 111 unseen contours. The last column rechecks the amount error at 1.2 times the reference receiver length. It neither resizes the pattern nor runs a second solve. [Scores](../reports/window_scores.csv) and [paired differences](../reports/window_pairs.csv).

Use the frozen Interval training paths in [the attachment study](joint-ease-results.md) and the sealed [allocation experiment](cone-allocation-results.md). Run on one CPU thread.

```bash
draw=(nice -n19 "$py" -B scripts/window_draw.py "$features" "$data" "$serial" "$plain" "$relations" "$trained" "$root")
grade=(nice -n19 "$py" -B scripts/window_grade.py "$root" "$paired" "$refs")
"${draw[@]}" --first
"${draw[@]}"
"${grade[@]}" --first
"${grade[@]}"
"${grade[@]}" --published
```
