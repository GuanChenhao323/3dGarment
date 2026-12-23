# Geometry-only responses matched diagnostic pass flags on both generators

[Protocol](resize-transfer.md) · [Totals](../reports/resize_transfer.csv) · [Paired contrasts](../reports/resize_transfer_pairs.csv) · [Prediction](../experiments/structure/predict_resize_transfer.py) · [Grading](../experiments/structure/grade_resize_transfer.py)

The two 8B adapters generated panels and stitches from the same 500 development images. Program also emitted commands. We used only verified raw drawings for the resize test. The eligible cohorts overlap on 47 images. Each drawing has its own seam addresses and edits. These are two related observations on a development set, with no independent test of generalization.

## What transferred

Robust selects the response with better cutting validity, then smaller summed worst excess over compatible commands, then less motion. It takes the first response on a tie. G denotes guarded equality. Band infers a single command from measured lengths. Envelope optimizes over every [parent-compatible command](resize-choice.md). The declaration diagnostic gets the original commands after predictions have been sealed. All methods use identical movement limits per vertex. The paired methods spend up to two solves per attempt, the fixed and diagnostic responses one.

| Strategy | Geometry passes / 952 | Certified | Program passes / 888 | Certified |
|---|---:|---:|---:|---:|
| G | 745 | 473 | 728 | 437 |
| Band | 637 | 417 | 624 | 390 |
| Envelope | 745 | 607 | 735 | 601 |
| G + Lookup | 769 | 494 | 748 | 461 |
| G + Band | 769 | 494 | 753 | 466 |
| Envelope + Band | 769 | 607 | 753 | 601 |
| Declaration diagnostic | 769 | — | 753 | — |

The paired rows use Robust. Zero spans account for 24 and 20 attempts. No certified response failed the independent checks. A certificate protects length requests under the stated vocabulary and original valid correspondence, conditional on the recorded lengths. It does not guarantee that a new drawing is valid.

* G + Band and the diagnostic agreed on every pass flag for both generators. Summed movement matched at micrometre precision on 628/952 and 550/888 attempts. On shared successes G + Band moved unpinned vertices an extra 1.024 mm [0.470, 1.521] and 1.144 mm [0.585, 1.644] on average. These are paired averages within parents followed by equal parent weights and descriptive 95% bootstrap intervals resampling 18 and 19 named stitch graphs.
* G + Band gained 24 edits over G on Geometry, with zero losses. The increase in mean success was 1.69 percentage points [0.00, 6.12]. G + Lookup reached the same passes there, so the directional preference over Lookup failed. Its five-edit deficit on Program did not transfer.
* The secondary Envelope + Band combination retained every success flag of G + Band with 113 and 135 additional certificates. It missed zero achievable passes among its two candidates. Selecting solely by cuts and satisfaction of each candidate's own commands (Fallback) missed 58 possible passes on each generator with that pair. The change in mean motion on shared successes relative to Robust G + Band was −0.040 mm [−0.125, 0.005] and −0.005 mm [−0.076, 0.062]. The intervals include zero. This method is a useful geometry-only control.

## Where the pipeline fails

Each cell averages the per-image fraction of passed attempts for either Robust G + Band or Robust Envelope + Band.

| Generator | Verified raw | Among verified | Among common 47 | All 500, missing = 0 |
|---|---:|---:|---:|---:|
| Geometry | 59 | 79.98% | 79.96% | 9.44% |
| Program | 58 | 82.54% | 78.46% | 9.58% |

The order reverses on the common images, where even the selected panels may differ. The all-image score measures generation followed by a requested edit. It is distinct from the original generation endpoint. The small eligible fraction limits what further conditional editing can achieve. Our next priority is the generation stage. We retain this two-response baseline for future editing comparisons and make no claim that emitted commands are required to match these pass flags.

## Reproduction

From the repository root run `experiments/structure/predict_resize_transfer.py ROOT VALIDATION DRAW`, followed by `experiments/structure/grade_resize_transfer.py ROOT VALIDATION DRAW REFS`. Use the [S111](resize-parents-results.md) private roots and the original frozen validation reference JSONL as REFS. Append `--published` on the sealed archives. The predictor replays the first eight eligible inputs before processing all 500 positions. The grader verifies original addresses, constraints and response coordinates for Geometry and joins the [previous](envelope-projection-results.md) sealed Program runs. Only aggregate tables are published. Rates in the CSV files use parts per million, distances use micrometres, and "na" denotes an uncomputed diagnostic certificate.
