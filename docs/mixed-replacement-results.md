# S242. More degree profiles did not improve recovery on new graphs

[Plan](mixed-replacement.md) · [Scores](../reports/mixed_scores.csv) · [Paired changes](../reports/mixed_pairs.csv) · [Support](../reports/mixed_support.csv) · [Search](../reports/mixed_trials.csv) · [Decisions](../reports/mixed_gate.csv)

The same image-generated host leads all five banks. Serial and Two reuse the original [separate searches](connected-replacement-results.md). Mix alternates them. Total and Profile reorder the same mixed attempts by stitch count and sorted counts of sewn edges per panel, respectively. Each bank keeps the host even if no legal edit exists. The output budget counts replacements. The mixed search inspects up to 4,096 proposals to form buckets even when an early prefix would suffice for Mix. Fixed output size does not imply equal runtime.

The grader rebuilt the transfers and checked the original scores of the two controls. It checked each unfamiliar hit against [independent enumeration](exhaustive-joins-results.md). Signed order checks the cyclic sequence of sewn ports, their partners and flip bits up to panel renaming. Exact includes free edges and their positions in the sequence. Neither measures coordinates or complete drafting programs.

The list columns allow reference selection separately for each metric. The count and degree columns use one blind selection for every metric, based on nine frozen model outputs. Degree uses the entire degree multiset, then signed-order votes, then exact votes. Equal scores favor earlier proposals. The host wins full ties.

## Results at 64 replacements

The first three result columns show signed order / exact contour. The final column counts new signed hits over the host, those with a voter predicting the required degree multiset, and those with a voter predicting the actual signed order. The latter two counts are nested subsets of the first.

| Images | Bank | Available | Count vote | Degree vote | Additional / degree support / signed support |
|---:|---|---:|---:|---:|---:|
| 500 | First | 301 / 177 | 301 / 177 | 301 / 177 | — |
| 500 | Serial | 366 / 269 | 301 / 182 | 309 / 187 | 65 / 38 / 32 |
| 500 | Connected | 369 / 255 | 300 / 180 | 306 / 185 | 68 / 35 / 29 |
| 500 | Mix | 379 / 290 | 300 / 181 | 308 / 187 | 78 / 43 / 35 |
| 500 | Total | 364 / 264 | 301 / 181 | 307 / 185 | 63 / 34 / 32 |
| 500 | Profile | 371 / 262 | 301 / 181 | 307 / 183 | 70 / 34 / 33 |
| 111 | First | 29 / 6 | 29 / 6 | 29 / 6 | — |
| 111 | Serial | 44 / 13 | 25 / 7 | 30 / 7 | 15 / 7 / 5 |
| 111 | Connected | 40 / 8 | 25 / 6 | 27 / 5 | 11 / 5 / 4 |
| 111 | Mix | 42 / 12 | 25 / 7 | 28 / 7 | 13 / 6 / 4 |
| 111 | Total | 38 / 8 | 25 / 7 | 28 / 7 | 9 / 4 / 4 |
| 111 | Profile | 40 / 8 | 25 / 7 | 29 / 7 | 11 / 5 / 5 |
| 42 | First | 4 / 4 | 4 / 4 | 4 / 4 | — |
| 42 | Serial | 8 / 7 | 4 / 4 | 5 / 4 | 4 / 2 / 1 |
| 42 | Connected | 5 / 5 | 4 / 4 | 4 / 4 | 1 / 0 / 0 |
| 42 | Mix | 6 / 6 | 4 / 4 | 4 / 4 | 2 / 1 / 0 |
| 42 | Total | 4 / 4 | 4 / 4 | 4 / 4 | 0 / 0 / 0 |
| 42 | Profile | 5 / 4 | 4 / 4 | 5 / 4 | 1 / 1 / 1 |

![Finite and exhaustive coverage compared with autonomous selection](../paper/mixed_replacements.svg)

For each row the last number is the [S241](exhaustive-joins-results.md) upper bound for the corresponding family without the attempt or output limits. The three mixed banks share the union bound. Coincident dots mean that the vote matched the list total. Reference selection is unavailable at inference.

## Search and decisions

The mixed generator visited 1,257,399 raw proposals and tested 108,324 distinct proposal indices across the three allocations. Each mixed bank retained 27,219 replacements over 500 images. On the 42 new graphs all five banks filled every slot. Counting each distinct degree multiset once per image, including the host, Profile used 2,691 of 2,730 possible distinct slots and Mix used 1,914. Yet Profile covered five signed orders and Mix covered six. Serial covered eight. At four edits all five lists retained only the original four signed successes on this group. On 111 unfamiliar contours Profile preserved eight exact sequences at 64 edits, below the required 13. All three criteria for further ranking failed.

Across 500 images the degree selector changed 76 Profile outputs. It gained 15 signed orders and lost nine compared with first (+1.20 percentage points, paired 95% interval −0.67 to +3.12). Of 70 additional signed hits in the bank, 36 had no voter for the correct degree multiset. Such a candidate cannot win because a tie at zero favors the host. Of the 34 with support, 19 were missed. Compared with Serial's degree vote, Profile gained one and lost three (−0.40 points, −1.24 to +0.39). The single selection on unfamiliar contours gained four and lost four. The change on the 42 new graphs was one gain, no losses (0 to +7.32 points). The five-design advantage required on all images was absent. We keep the initial drawing policy.

Changing only how many distinct profiles survive cannot supply the missing image evidence. Even fully enumerating both edit families misses 25 of the 42 new graphs. The next generator comparison should test a source of sewing information beyond these nine votes and a single exchange, with the original input permissions. This result does not evaluate drafting commands, solver behavior or the reserved T2 endpoint.

## Replay

Use the [CPU environment](sewn-spacing-replay.md) and preserve the S230, S239 and S241 archives on the server. Use `--published` for existing results, together with `--full` when replaying all predictions. Verification does not overwrite sealed files. The commands below describe a fresh run.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_mixed_blocks.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_mixed_blocks "$star" "$data"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_mixed_blocks "$star" "$data" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_mixed_blocks "$star" "$data" --full
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_mixed_blocks.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_mixed_blocks "$star" "$data" "$paired" "$refs" "$(sha256sum "$star/predict_mixed_blocks/all/done.json"|cut -d' ' -f1)"
python -B -m experiments.structure.plot_mixed_blocks
python -B -m pytest -q -p no:cacheprovider tests/test_mixed_block_reports.py
```

All differences and interval endpoints are in parts per million. Resampling uses the initial action stream as the cluster, 10,000 replicates and seed 1212. The 42 graphs absent from training are a subset of the 111 unfamiliar contours within the 500 development inputs. No reserved images enter these comparisons.

Prediction receipts for eight and 500 images begin with `80a80df4` and `734ef288`, respectively. Grade receipts begin with `11df857c` and `f652c80e`. The checked full prediction digest is `734ef288c3a7a525f17f57845243f61220ae32c19bd93de8c64ffda305a9b666`.
