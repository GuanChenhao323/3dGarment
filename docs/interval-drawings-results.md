# Interval decisions on generated Free drawings

[Protocol](interval-drawings.md) · [Blind decisions](interval-neighborhood-results.md) · [Drawing](../scripts/draw_interval_programs.py) · [Verification](../scripts/grade_interval_programs.py) · [Summary](../scripts/summarize_interval_programs.py)

**Keep the original Typed reader as the comparator.** Interval improved the mean count of joint successes from 74.67 to 78 per 500, with a paired image interval spanning zero. Cutting failures increased in every fit. Mean panel IoU and stitch F1 decreased. The registered preservation checks failed. Neither numerical training nor extrapolation to new graphs is supported by these results.

## What reached the drawing?

The frozen image generator supplied panel boundaries and stitch partners. Within each Typed fit, all interventions started from its identical Free drawing. We reused earlier solutions only for identical requests on the same draft of the same image. The four new readers required 2,061 additional solves across 500 images. The maximum allowed vertex movement was 10 mm in L1. We sealed the full batch before geometric verification and replayed the earlier Original check on the pilot. There were no generation, solver or relation rejections for the four readers. A returned solution can still violate a sewing request.

Joint success requires full recovery of the intended requests under the initial geometric correspondence, satisfaction of the emitted commands and independent verification including cutting and rematching. Each cell lists counts per 500 for structural seeds 1212, 1214 and 1215. The interval reader is shared across seeds. The raw drawings carry no requests. Declared uses privileged reference information. Marginal generates its own graph. The other rows use the same Typed graph. Median uses Interval roles with training medians. Pair is the earlier forest comparator.

| Reader | Complete requests | Verified | Joint | Cutting failures |
|---|---|---|---|---|
| Original | 95 / 91 / 97 | 77 / 73 / 82 | 74 / 72 / 78 | 70 / 69 / 75 |
| Equal | 41 / 40 / 39 | 66 / 63 / 66 | 35 / 34 / 34 | 76 / 76 / 81 |
| Mode | 92 / 87 / 92 | 84 / 80 / 84 | 74 / 70 / 74 | 71 / 69 / 79 |
| Marginal mode | 92 / 88 / 86 | 81 / 81 / 82 | 72 / 72 / 72 | 70 / 67 / 70 |
| Pair | 98 / 95 / 101 | 78 / 76 / 82 | 75 / 73 / 78 | 73 / 72 / 80 |
| Median | 99 / 94 / 99 | 85 / 81 / 87 | 78 / 74 / 79 | 73 / 69 / 78 |
| Role | 101 / 97 / 104 | 86 / 81 / 86 | 81 / 76 / 81 | 73 / 71 / 78 |
| Matched | 101 / 97 / 104 | 86 / 81 / 86 | 81 / 76 / 81 | 74 / 72 / 79 |
| Interval | 101 / 96 / 103 | 86 / 81 / 86 | 80 / 74 / 80 | 75 / 72 / 80 |
| Declared | 184 / 183 / 182 | 103 / 96 / 104 | 103 / 96 / 104 | 76 / 75 / 81 |

[Full scores](../reports/intdraw_scores.csv) · [Changes](../reports/intdraw_changes.csv) · [Paired intervals](../reports/intdraw_effects.csv). In these tables `reader=joint` denotes Interval, while the `joint` column measures success under all three checks. Raw program fields are placeholders. T2 counts for Interval were 120 / 111 / 114, versus 114 / 107 / 110 for Original. T2 permits incomplete coverage. This 500-image development comparison is separate from the reserved evaluation.

Relative to Original, the joint difference was +0.67 percentage points (95% paired image interval −0.40 to +1.80, contour interval −0.14 to +1.48). The cutting failure difference was +0.87 points (image interval +0.20 to +1.73). IoU and stitch F1 changed by −0.000527 and −0.001285. Against Equal, Interval gained 8.73 points of joint success. Against Mode, the gain was 1.07 points with an image interval of −0.13 to +2.40. Both Role and Matched attained four more joint successes than Interval across repetitions. Repeated development checks limit statistical interpretation.

## Where ordered gains disappear

[First failures](../reports/intdraw_transfer.csv) · [Distinct designs](../reports/intoverlap_counts.csv) · [Overlap computation](../scripts/audit_interval_overlap.py)

Of 37 plans newly passing the ordered program check, **19 became joint successes**. Nine lacked a complete geometric correspondence, seven failed to satisfy their own commands and two failed remaining verification. Of the 14 ordered regressions, eight had been joint successes. On the 323 plans passing both ordered checks, joint successes decreased from 216 to 215. This accounts for the net gain of ten. The extra cutting failures across the entire cohort did not cause any of the 18 first failures among newly passing plans.

The 19 joint gains involved nine distinct designs from seven signed-contour groups. Nine losses involved four designs. None of these changed outcomes occurred on the 111 unfamiliar contours. In the overlap table a positive change in `t1_fail` is harmful.

Only 4 / 4 / 6 of 111 unfamiliar designs had complete geometric correspondence on the Typed plans. Even Declared reached zero joint successes there. None of the 42 novel graphs had complete correspondence in any of the three fits. This localizes a necessary next test to the structure and geometry generated before command selection. The three Typed fits admitted 4 / 4 / 3 correct sewing orders on novel graphs before geometric checks. The [earlier reassignment bound](native-matching-results.md) left only two unfamiliar designs potentially recoverable by changing matches for Original or Pair. Prioritize how panel and stitch counts are predicted before constructing the graph. A reader on the same fixed addresses cannot supply missing partners. The 42 designs measure novelty against training graphs and do not certify that a design lies outside a component library.

## Reproduction

Use the [Typed study paths](typed-links-results.md#replay), its `twice` function, the existing axis fit, the regional and repeated Typed predictions and [Free drawings and scores](native-forest-results.md). The first three calls require a fresh private training destination within the study. The scripts refuse to overwrite trained weights. Keep all per-image outputs private. Use single-threaded CPU libraries.

```bash
twice scripts/train_interval_neighbors.py "${d[@]}" "$paired" "$star"
twice scripts/train_interval_matched.py "${d[@]}" "$star"
twice scripts/predict_interval_neighbors.py "${d[@]}" "$star"
twice scripts/grade_interval_neighbors.py "$star" "$paired" "$refs"
twice scripts/draw_interval_programs.py "$star"
twice scripts/grade_interval_programs.py "$star" "$paired" "$refs"
twice scripts/summarize_interval_programs.py "$star"
twice scripts/audit_interval_overlap.py "$star"
```

For replay from the frozen training archive, use `--published` on a single full invocation of the third, fourth, seventh and eighth commands. Use `--replay` on the fifth and sixth commands to recompute the drawings and independent checks. The released aggregates are tied to the frozen prediction receipt. A new training run requires its own prediction digest and separate output folders before grading. The private data and image features are prerequisites for exact replication.

Training receipts begin c9c2a861 and 712d7424. Blind prediction and ordered grading begin 2f823afd and 7d4a4586. Full drawing, verification, summary and overlap receipts begin 0ff8bdae, 25b2359c, 4ab4bd0f and 51b06c48.
