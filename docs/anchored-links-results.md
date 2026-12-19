# Most missing panels were absent before joint decoding

[Protocol](anchored-links.md) · [Plans](../reports/seamgate_scores.csv) · [Paired changes](../reports/seamgate_effects.csv) · [Panel sets](../reports/seamgate_rosters.csv)

The training intervention retained all 181,942 nonempty panel-pair decisions. Of 1,838,058 empty labels, 94,913 remained conditional on the chosen endpoint being present. All three classifiers replayed the unmodified two-epoch pilot exactly with conditioning disabled. Every new plan satisfied the check between the compiled objective and the direct conditional score. All six models produced 500 valid plans.

## Before and after exact cover

The local column thresholds the marginal probability of a panel being present at one half. The final column uses the selected panel set after decoding. Counts of correct sets are per design. Missing and extra counts refer to individual named panel slots. The rotation supplies panel scores from another image.

| Group | Typed training | Rotated sets | Local sets | Fixed / lost sets | Final sets | Missing before → after | Extra before → after |
|---|---|---:|---:|---:|---:|---:|---:|
| 500 | Original | 13 | 368 | 16 / 7 | 377 | 299 → 303 | 188 → 183 |
| 500 | Conditional | 12 | 370 | 22 / 11 | 381 | 305 → 307 | 191 → 188 |
| 111 | Original | 0 | 52 | 9 / 3 | 58 | 142 → 145 | 85 → 81 |
| 111 | Conditional | 0 | 56 | 8 / 6 | 58 | 150 → 154 | 66 → 70 |
| 42 | Original | 0 | 16 | 4 / 1 | 19 | 80 → 72 | 34 → 34 |
| 42 | Conditional | 0 | 17 | 2 / 3 | 16 | 73 → 76 | 25 → 37 |

On the 42 novel graphs, Original restored 14 missing panels and dropped six previously present reference panels. Thus 66 of 72 final omissions were already absent in the local decision. Conditional restored six and dropped nine, leaving 67 of 76 omissions shared between stages. The panel head contains substantial image information. These counts do not establish which omitted pieces are visually identifiable. The final decision uses both the mask and the bundle scores. The comparison does not isolate the effect of any individual constraint.

## Unlabeled panel graphs and ordered instructions

| Designs | Model | Both counts | Graph | Order and flip | Exact contour | Complete ordered instructions |
|---|---|---:|---:|---:|---:|---:|
| 500 | Typed | 319 → 322 | 308 → 311 | 296 → 299 | 180 → 178 | 113 → 113 |
| 500 | Shuffled | 324 → 325 | 314 → 317 | 303 → 302 | 180 → 177 | 98 → 96 |
| 500 | Marginal | 336 → 324 | 325 → 318 | 308 → 305 | 179 → 181 | 107 → 103 |
| 111 | Typed | 34 → 34 | 29 → 30 | 24 → 25 | 5 → 4 | 2 → 4 |
| 42 | Typed | 6 → 4 | 5 → 3 | 4 → 3 | 3 → 1 | 0 → 0 |
| 42 | Shuffled | 7 → 5 | 6 → 3 | 5 → 2 | 2 → 1 | 0 → 0 |
| 42 | Marginal | 9 → 6 | 8 → 5 | 7 → 5 | 3 → 2 | 0 → 0 |

Arrows show original → conditional. The 42 are nested in the 111 and 500. On the 42 Typed gained one graph and lost three, a change of −4.76 percentage points (paired image 95% interval −14.29 to +4.76). Of 39 remaining graph errors, 13 had the right named panel set. Ordering includes stitch flips. The instruction check requires type, donor and amount under one common ordered correspondence. Even the increase on the 111 yielded no complete instructions on the 42. **Stop this training variant at seed 1212.** We did not generate physical coordinates or run assembly for this screen.

## Replay

Use the [Typed paths](typed-links-results.md#replay) and existing [interval grades](interval-drawings-results.md#reproduction). Use a new run directory for new fits. The pilot and full receipts start 18fba679 and 0a57d99a for training, f1942ace and b78fde18 for generation, 6c291589 and c6e54e0f for scoring.

```bash
twice scripts/train_anchored_links.py "${d[@]}" "$paired" "$star"
twice scripts/plan_anchored_links.py "${d[@]}" "$star"
twice scripts/grade_anchored_links.py "$star" "$paired" "$refs"
```

On an existing archive use the last two commands once with `--replay` and `--published` respectively.
