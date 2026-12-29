# S273. A cut check can preserve the observed joint gains

[Plan](cut-before-solving.md) · [Drawing choice](../experiments/structure/select_corner_cut.py) · [Evaluation](../experiments/structure/grade_corner_cut.py) · [Scores](../reports/corner_cut_scores.csv) · [Comparisons](../reports/corner_cut_pairs.csv) · [Decision](../reports/corner_cut_gate.csv) · [Movement](../reports/corner_shift_tail.csv)

We chose this follow-up after seeing [S272](corner-requests-results.md). An image-conditioned drawing can already contain cut defects before the final solve. If it fails T1, use Free coordinates with exactly the same commands. We made this choice before looking at the two final solutions. The selection driver reads the frozen prediction archive, which contains projections, but inspects only the raw geometry, commands and addresses. We sealed all decisions before joining them with S272 scores. In a live implementation one additional Free vector evaluation can be needed. The solver still runs once.

![T2 assignment completeness and the raw cut check](../paper/corner_outcomes.svg)

## What the check changes

Among 500 designs, the Coupled image policy reverted to Free 87 times. Final cut failures dropped from 86 to 60. The 26 corrected cases came with six fewer T2 passes. No verified or joint outcome changed. Stitch F1 improved by .00613 [95% interval .00151, .01115]. This improvement was measured on the same data that prompted the safeguard.

| Policy | Fallbacks | T2 | Verified | Joint | Cut failures | Mean IoU | Stitch F1 | Contour distance (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Free image | 0 | 111 | 83 | 78 | 73 | .7445 | .7693 | 16.74 |
| Signal image | 86 | 128 | 89 | 84 | 61 | .7440 | .7675 | 16.85 |
| Late image | 88 | 161 | 106 | 95 | 69 | .7421 | .7714 | 16.93 |
| Coupled image | 87 | 158 | 103 | 96 | 60 | .7444 | .7680 | 16.85 |
| Coupled lookup | 75 | 146 | 102 | 92 | 58 | .7390 | .7530 | 17.32 |
| Coupled equality | 90 | 215 | 100 | 41 | 64 | .7341 | .7562 | 18.17 |

Against Free, Coupled image gained 19 joint successes and lost one. It gained 23 verified designs and lost three. It removed 13 cut failures without adding any. This protection follows from the choice of drawing and the existing solver's check against new defects. The mean IoU and F1 differences were −.00014 and −.00123. Both met the .002 development tolerances. The interval for F1 was [−.00962, +.00696]. Meeting a point estimate criterion gives no statistical guarantee of noninferiority.

Against Coupled lookup with the same check, the image policy gained five joint successes and lost one, +0.80 points [−0.20, +1.92]. It had two more cut failures, with five new and three corrected. T2 improved by 2.40 points [0.21, 4.77]. Mean IoU improved by .00533 and F1 by .01503. Verified outcomes differed by one on net. The decision still fails. None of the five policies gained or lost a single joint success relative to its own unguarded version. All 42 new graphs still failed jointly.

## Why the fallback is limited

The median of the largest L1 vertex shift from Free before selection was 42.77 mm on Coupled image, with the 90th percentile at 110.46 mm. Of 70 designs above 100 mm, 39 failed the final cut test. The maximum fell from 961.73 to 405.82 mm after selection. The 100 mm split describes this tail and never changes the choice. The safeguard cannot guarantee fidelity or recover a missing partner. Even a valid cut can correspond to the wrong garment.

**Decision.** Keep the safeguard for comparison under identical conditions. Retain Free as the unmodified baseline and Late as a control. An independent comparison of command policies remains necessary. In particular, the 96 joint successes out of 97 completely correct programs leave at most one additional joint success from improving execution alone on those fixed designs.

## Reproduction

Use the [S272 environment](corner-requests-replay.md), frozen drafts and sealed grades. The raw geometry selector uses revision `69809059`. The grading driver uses `8e5e9ee7`. The first two commands within each step generate and check the first eight cases. For completed studies append `--published` to the full command for recomputation.

```bash
select_cut() {
    taskset -c 27 "${cpu[@]}" -m experiments.structure.select_corner_cut "$star" "$@"
}
select_cut
select_cut --published
select_cut --full
grade_cut() {
    taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_corner_cut "$star" 34fa97d73e66dcf6d46bccf716903d430958e8a9a431a9d27a1ea08a74606db2 "$@"
}
grade_cut
grade_cut --published
grade_cut --full
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_corner_cut_reports.py tests/test_corner_outcomes_plot.py
```

The full grading receipt was `27e633dab8b9221cd69a4c4e641ee22a210ebcffdf131458e6406a5cb8604ecb`. Run `python -B -m experiments.structure.plot_corner_outcomes` to recreate the figure from the two score tables.
