# A second pass on failed gathers in autonomous drawings

[Protocol](gather-neighbors.md) · [Endpoint optimization](../experiments/structure/gather_neighbors.py) · [Blind drawing](../experiments/structure/refine_gather_neighbors.py) · [Independent grading](../experiments/structure/grade_gather_neighbors.py)

## A constraint on the interpretation

We overlooked a [previous upper bound](fixed-program-bound-results.md) when specifying the adoption criterion. With the original Program instructions fixed, every verified drawing with a correct and satisfied program must be among the 67 complete instruction recoveries. Three of those have no admissible lengths even after letting adjacent edges move independently inside their endpoint bounds. Base already reaches the remaining 64. An additional Joint pass is therefore impossible under the stated restrictions. We retain the criterion and treat any count above 64 as an inconsistency to investigate. The effect on individual reference seams and on the two lookup controls is still an empirical question. No result here justifies a further solver sweep.

## Local motion

Each image has two independently generated 8B drawings, including their own contours and pairings. E uses Program's own instructions, P uses the training lookup on the same Program drawing and G uses that lookup on Geometry. Retain the original 32 Program and 26 Geometry generation failures among the 500 trials. For each policy take its archived projection as Base. Each predicted gather that still fails the 3 mm tolerance is a target. We minimize linearized excess over 2.99 mm with a movement cost of .02 per mm. We charge movement in the second step and enforce the 10 mm L1 limit on the total displacement of every vertex from the initial generation.

Open and Protected share the same endpoints and nonlinear checks. Protected also limits length changes of all other sewn edges to .25 mm in the linearization and .50 mm on the curves. The common checks reject any new violation of a passing issued instruction, but the independent reference at that address can still disagree with what was issued. We audit these failures on the initial assignment and rematch changed outputs separately.

## Outcomes on 500 generated designs

[Scores](../reports/gather_neighbors.csv) · [Fixed-reference changes](../reports/gather_neighbor_requests.csv) · [Paired contrasts](../reports/gather_neighbor_pairs.csv) · [Decision](../reports/gather_neighbor_gate.csv)

No solve raised an exception. All 500 inputs remain in each row. The whole-design counts below were identical for Base, Open and Protected. The active column counts designs with an issued gather still outside tolerance after Base. Eligible counts active designs with a correct complete program that failed Joint. All three policies had **zero** eligible designs. Even where the earlier independent bound left room for a solver gain on a lookup policy, a failed predicted gather could not trigger a gain here.

| Source | Active | Eligible | Complete | Full program | T2 | Complete T2 | Verified | Joint | Cut failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E | 226 | 0 | 126 | 67 | 108 | 78 | 76 | 64 | 38 |
| P | 257 | 0 | 126 | 64 | 104 | 76 | 73 | 58 | 30 |
| G | 251 | 0 | 141 | 70 | 109 | 81 | 76 | 63 | 28 |

The issued requests and independent requirements measure different things. In the following table *issued gains* counts previously failing predicted gathers brought within tolerance. *Repaired* and *broken* count transitions against the independent reference, including all matched addresses. *Other broken* is the subset outside the targeted pairs. Drift counts individual non-target sewn edges whose length changed by more than 0.50 mm from Base.

| Source | Pass | Designs moved | Drift | Issued gains | Repaired | Broken | Other broken | IoU | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E | Open | 116 | 479 | 169 | 6 | 13 | 1 | .671093 | .611307 |
| E | Protected | 140 | 0 | 161 | 12 | 21 | 2 | .671078 | .612426 |
| P | Open | 105 | 522 | 81 | 18 | 5 | 1 | .671842 | .608959 |
| P | Protected | 156 | 0 | 66 | 16 | 11 | 2 | .671884 | .610738 |
| G | Open | 108 | 557 | 45 | 10 | 1 | 0 | .680171 | .625502 |
| G | Protected | 152 | 0 | 70 | 14 | 6 | 0 | .680229 | .625406 |

## Why a smaller motion on neighboring edges was insufficient

For E, 1,519 of 2,288 issued gathers failed at Base. Of these 1,519 targets, 1,059 had no independent match and could not contribute to the paired seam comparison. Of the 460 matched targets, 91 required equality, 89 required ease and 280 required gathering. Even the last group can have the wrong donor or amount. Protected gained nine passes and lost nineteen on those 460 addresses. On the remaining 7,172 matched stitches it gained three passes and lost two. The comparable Open loss on non-target stitches was one. Limiting edge motion worked mechanically, yet it did not reduce the number of newly broken neighboring references. A submillimeter length change can still cross a tolerance.

On the 111 unfamiliar contours, Protected brought 65 additional issued gathers within tolerance for E while losing twelve reference passes and gaining none. Within the 42 unfamiliar graphs the corresponding figures were 25 issued gains, one reference loss and no reference gains. There were no complete initial matches in either subset. We keep Base and move the next question to [predicting a numerical request](neighbor-gather-readout.md) before final execution.

## Reproduction

Use the [paired development paths](paired8-direction-results.md#replay) and the original independent projection archives. Run from the repository root with the scripts directory on PYTHONPATH and a single CPU thread.

```bash
set -e
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.refine_gather_neighbors "$star" "$val" "$addr" $phase
done
sealed=$(sha256sum "$star/gather_neighbors/all/done.json" | cut -d" " -f1)
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.grade_gather_neighbors "$star" "$val" "$addr" "$refs" "$sealed" $phase
done
```

Pass `--full --published` to either module to recompute its full records from sealed inputs. The private output archives record the input row digests and ranks. The first eight predictions and grades reproduced before scaling up.

| Stage | SHA-256 of done.json |
|---|---|
| Blind updates | `d762350da1a8d6f5fc4a6e29d5ac61cbd6dbd1d3e09ec1fffb865e4e96cdb2f0` |
| Independent grades | `0a83bf38ccd4cbe53a39c4e267c86c8146f1fab3cfc70cbb08cd69593b59d86e` |
