# Two candidates for the same design

[Decision protocol](paired-proposals.md) · [Scores](../reports/two_proposal_scores.csv) · [Contribution of each generator](../reports/two_proposal_union.csv) · [Paired effects](../reports/two_proposal_pairs.csv) · [Figure source](../paper/plot_paired_proposals.py)

## S497. What does a second proposal add?

The [preceding study](local-identity-results.md) could change the projection of one Program drawing, but its six outputs together covered only 64 Joint cases. Here [Height](height-drawings-results.md) and [Program](paired8-results.md) independently produce geometry, stitch partners and commands for each image. Of the 500 inputs, 52 passed Joint with both generators, 26 with Height alone and 12 with Program alone. The selector recovered eight of the latter 12, reaching **86 of 500**. On the four missed cases both candidates had passed their own checks.

![Joint successes on two independent proposals per image](../paper/paired_proposals.svg)

Height predicts a spatial plan and the Free model draws its panels. Program is the autoregressive 8B adapter. Both see the same design image. Their encoders, output vocabularies and solvers differ. The primary comparison fixes both raw drawings. Lookup uses the most frequent training command vector on each selected spatial option and Procedure on the 8B drawing. Predicted uses the generators' own commands. Equal joins all pairs at equal length. Each active policy uses the generator's existing projection within a 10 mm L1 displacement per vertex. Direct and Geometry are the corresponding independently trained structural controls. Direct uses a smaller output head. We match proposal counts and reuse completed inferences. We make no claim of equal computation across model families.

The selector prefers the spatial drawing. Switch to 8B only if it passes and the first drawing fails, with a parsed output preferred to rejection. Passing requires a clean T1 cut and every requested length within 3 mm. Raw has only the cut check. A failure of both candidates retains the preferred parsed drawing for scoring. The [selection code](../experiments/structure/paired_proposals.py) has no reference input. It reconstructs coordinates and tests the generated operations directly. The [grader](../experiments/structure/grade_paired_proposals.py) verifies the selection bits against the independent archives and checks raw target residuals. Both the 32 Program rejections and the 26 Geometry rejections count among the 500 attempts of each 8B model. Their respective spatial partners always returned drawings.

| Generators | Policy | 8B chosen | Complete | Cut failures | T2 | Verified | Joint | Mean IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Height + Program | Raw | 70 | 185 | 11 | 0 | 0 | — | .740005 | .749341 |
| | Equal | 28 | 187 | 76 | 118 | 76 | 38 | .738207 | .762695 |
| | Lookup | 50 | 185 | 70 | 131 | 96 | 78 | .740731 | .758891 |
| | Predicted | 49 | 185 | 66 | 131 | 93 | 86 | .741595 | .763855 |
| Direct + Geometry | Raw | 67 | 186 | 11 | 0 | 0 | — | .745101 | .748748 |
| | Equal | 31 | 190 | 71 | 120 | 76 | 40 | .740082 | .764508 |
| | Lookup | 62 | 188 | 65 | 133 | 95 | 82 | .741010 | .760049 |

Raw illustrates a failure of the selection rule. The spatial drawings pass the cut check often, yet none pass T2 before projection. Preferring them on ties missed every verified raw 8B drawing. Reversing preference on predicted outputs gave 74 Joint, 86 Verified and .666972 stitch F1. The result depends on which source is preferred. The 106 cases where both predicted candidates passed the internal checks coexist with 311 where neither passed.

### Selection and execution

Using the same Height and Program drawings, Predicted gained eight Joint cases and lost none against Lookup. The difference was +1.6 percentage points [0.55, 2.80] across 325 target contour groups. Compared with Direct and Geometry using lookup, the difference was +0.8 points [−0.67, 2.35], with ten gains and six losses. Intervals use 10,000 paired group resamples and seed 1212. All results are exploratory.

| Which rule chose the drawing? | Which rule was executed? | Verified | Joint |
|---|---|---:|---:|
| Lookup | Lookup | 96 | 78 |
| Predicted | Lookup | 93 | 78 |
| Lookup | Predicted | 94 | 85 |
| Predicted | Predicted | 93 | 86 |

Switching the executed instructions first gave seven additional Joint passes. Switching them last gave eight. Averaging these two orders assigns 7.5 of the eight additional passes to execution and 0.5 to routing. Each fractional contribution is an average over substitution orders. The two mixed rows require the outputs from both policies and serve as diagnostics.

### Decision

Keep the two-proposal comparison as a diagnostic. The primary Joint difference clears its interval check. The independent generator control leaves a margin of only four Joint cases, below the required five. Verification fell by three against the primary lookup and two against the independent lookup. Against Height alone, mean IoU declined by .002915 and F1 by .005419, beyond both .002 limits. Neither predicted candidate achieved Verified on any of the 111 unfamiliar contours, including 42 novel graphs. Direct with Geometry and lookup verified two unfamiliar contours, including one Joint pass. Neither system passed Joint on a novel graph. Reranking these predicted candidates cannot recover that coverage.

The common-budget evaluation proposed by [Xing et al.](https://www.mdpi.com/1424-8220/27/1/101) includes a drape test. Joint here means independent 2D verification, agreement with the reference program and satisfaction of the generated requests. The union uses the reference result of both candidates. It is an upper bound on selecting one of them. Neither count demonstrates successful assembly.

## S498. Why did verification and Joint move in opposite directions?

[Audit protocol](proposal-discordance.md) · [Discordant outcomes](../reports/proposal_discordance.csv) · [Group checks](../reports/proposal_group_checks.csv)

Five of the eight additional Joint designs already passed independent geometric verification under Lookup. In three of those designs Lookup missed one instruction and in two it missed six. Both methods selected the same generator in all five. The remaining three gained geometric verification as well as Joint. Across all eight, only one gain involved switching generator.

In the other direction, seven drawings that passed verification under Lookup lost it under Predicted. **Every one of those seven had already failed instruction agreement under Lookup.** Four failed the reference residual test under Predicted, two failed T2 and one lacked a complete initial correspondence. These are the first failed tests in protocol order. A further image gained verification without recovering its full program. The four gains and seven losses explain the net decline of three verified drawings. The table uses v for independent verification, f for full instruction agreement and s for compliance with the generated program. An error count of −1 denotes incomplete correspondence.

The eight Joint gains span seven of 325 contour groups and four of 262 signed sewing orders. Removing any one order leaves at least five net gains. Resampling sewing orders gives a 95% interval of +0.22 to +3.02 percentage points for the primary Joint difference. Giving every order equal weight reduces the mean advantage to +0.14 points. Against the independent Direct and Geometry lookup system the interval is −0.96 to +2.53 points. The evidence supports better recovery of the instructions on these fixed candidates. It does not establish an improvement in overall geometric verification or unfamiliar styles.

## Reproduction

Use the [Height study](height-study-replay.md) private root and paired corpus together with the [8B development paths](paired8-direction-results.md). The geometry validation files must have identical hashes. Use the pinned spatial and autoregressive archives. Run selection before scoring, then the retrospective check. Each command below shows a published full replay. For a fresh study directory first run its command without either flag for the first eight, then with only `--published` to compare, then with only `--full` to write all 500. The grading step needs the selection receipt shown below. Use the original commits for exact source hashes.

```sh
python -B -m experiments.structure.paired_proposals "$star" "$paired" "$val" "$addr" --full --published
python -B -m experiments.structure.grade_paired_proposals "$star" "$paired" "$val" "$addr" "$refs" fb6c6273faf7d4c649d6be19dd24c0bf0a5ed190895666a6ca02687d5b3ceef2 --full --published
python -B -m experiments.structure.proposal_discordance "$star" "$val" "$addr" "$refs" --full --published
python -B paper/plot_paired_proposals.py
```

Selection, grading and audit receipts in order

```text
fb6c6273faf7d4c649d6be19dd24c0bf0a5ed190895666a6ca02687d5b3ceef2
46262376305a7bf7f53ab992a02b5f445558d1d03e64336e5f66eb25941d5264
623a44f6474121cb630672dc1566fd9c846763a879c2a8ee01de949e228e97c6
```
