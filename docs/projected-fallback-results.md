# S219. T2 depends on how unmatched seams are checked

[Plan](projected-fallback.md) · [Replay code](../experiments/structure/projected_fallback.py) · [Paired results](../reports/projected_fallback_pairs.csv) · [Failure sources](../reports/projected_fallback_causes.csv)

We restored all 1,000 projected drawings for the [S207 comparison](projected-localization-results.md#independent-matching-after-projection) using each arm's own initial correspondence and transferred operations. Every registered T2 decision replayed. In 317 designs the two arms had identical lists of initial reference addresses, including any missing assignments.

## Which checks failed?

| Subset | Failing arm | Designs | Matched only | Fallback only | Both |
|---|---|---:|---:|---:|---:|
| All | Predicted |81|18|39|24|
| All | Equal |33|33|0|0|
| Identical assignment | Predicted |37|12|23|2|
| Identical assignment | Equal |33|33|0|0|

Each row requires the other arm to pass T2. No discordant drawing lacked any reference match, omitted a required check or incurred a structural failure. The 81 Predicted losses had 116 failed matched seams across 42 designs and 328 failed fallback seams across 63. All 328 carried predicted gather requests. We cannot tell from these failures alone whether gathering was appropriate at the unmatched addresses. Of the 328 failures, 95 occurred among designs with identical assignments. Keeping assignments unchanged does not guarantee a match for every seam.

## Sensitivity and limits

| Criterion on 500 images | Predicted | Equal | Gains | Losses | Net |
|---|---:|---:|---:|---:|---:|
| Registered T2 |181|229|33|81|−48|
| T2 with complete initial match |118|100|26|8|+18|
| Credit failures confined to fallback |236|230|49|43|+6|

The sensitivity calculation grants credit to 55 more Predicted and one more Equal drawing. It applies to both arms on all 500 images, including cases where both originally failed. It cannot verify any unmatched seam. Within the 317 identical assignments the net change went from −4 to +19 under this relaxation.

Only 39 of 81 losses were confined to the fallback. This falls short of a majority even though the sensitivity calculation changes the ranking. We therefore retain registered T2 and next trace the failures on matched seams before changing construction. The [earlier feedback study](t2-reversal-results.md) involved different coordinates and is kept separate.

## Reproduction

Use the [server environment](sewn-spacing-replay.md) after S207. The first eight and full receipts start with `3a3e815a` and `41534b33`. Add `--published` to the replay to compare sealed records.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_projected_fallback.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.projected_fallback "$star"
python -B -m pytest -q -p no:cacheprovider tests/test_projected_fallback_reports.py
```
