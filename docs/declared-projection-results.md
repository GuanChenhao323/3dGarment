# What changes when a generated drawing gets the right requests?

On the 500 development images, 84 predictions passed the joint test. Giving the evaluator the right requests on fully matched patterns raised this to 87 with unchanged coordinates and **115 after projection**. Of the 31 additional successes, 28 required new coordinates in this comparison. This is an experiment with privileged labels. A deployed generator would have to infer those requests itself.

## S44. Hold the drawing fixed before projection

Use the [diagnostic protocol](declared-projection.md) on the same image-generated panel graph and Mode-selected starting drawing as [S42](visual-seam-vote-results.md). Here Mode selects coordinates and Program supplies instructions. Using Program for both choices gives a different baseline of 86. At 321 of 500 inputs, independent matching failed to assign every stitch on both sides. We retain Program unchanged there. The evaluator never fills in partial lists. The remaining 179 are partitioned by the original predictions. “Correct” allows the existing 3 mm independent reference tolerance.

| Original list | Designs | Program | Replace list only | Replace and solve | Linear screen passes |
|---|---:|---:|---:|---:|---:|
| Correct | 92 | 84 | 84 | 84 | 86 |
| Amount errors only | 40 | 0 | 0 | 15 | 15 |
| Type or donor error | 47 | 0 | 3 | 16 | 16 |
| Incomplete assignment | 321 | 0 | 0 | 0 | — |
| Total | 500 | 84 | 87 | 115 | 117 |

Replacing the entire list in the last error group may also correct amounts. It does not identify an effect of role alone. The mean change in joint success after projection was +6.20 percentage points versus Program (paired 95% interval +2.47 to +10.39 across 10,000 resamples of 325 contour groups). Fourteen groups gained and none lost. No case switched from pass to fail. The change from attaching the exact list to executing it was +5.60 points. Both comparisons describe repeated development data with reference access.

Among the 179 assignments, mean panel IoU rose from .824738 to .826434 and stitch F1 fell from .991915 to .991224. Cut failures stayed at five. These means pass the diagnostic thresholds. The F1 interval for the change was [−.007056, +.004425], so the estimate does not establish equivalence. The post-solve checker lost 29 matches and reassigned 17 versus 20 and 12 for Program. Relative to the raw drawings, the number of corrected seam violations rose from 1,557 to 1,698 and newly introduced violations fell from 29 to zero. The maximum displacement was 10 mm. Rejections and solver errors were zero.

Only seven of 111 unfamiliar contours had complete correspondence. Joint success rose from one to two on those 111. No design among the 42 unfamiliar graphs had complete correspondence. A test conditional on complete matches cannot answer how to generate new topologies.

[All metrics](../reports/projection_scores.csv) · [Paired intervals](../reports/projection_pairs.csv) · [Failure counts](../reports/projection_causes.csv)

## S45. Why did 64 fully assigned drawings still fail?

Two passed the linear screen but failed the final check, one on cutting and one on rematching. The remaining 62 had residual violations and failed the linear screen. The [interval experiment](projection-barriers.md) tests what would happen if each stitch could move independently.

| First obstruction identified | Designs |
|---|---:|
| At least one stitch fails even with independent endpoint and control motion | 36 |
| Only the direction-preserving interval rules out an isolated stitch | 17 |
| No isolated failure, but one request conflicts with panel closure | 1 |
| Requests feasible individually under closure, infeasible together | 8 |

We start with each edge's attainable lengths under direction-preserving motion, ignoring neighboring edges. If these intervals already allow the stitch, freeing directions cannot rule it out. For rejected stitches we also test an outer bound under independent 10 mm L1 motion of each endpoint and Bézier control. A line uses the distance to the relative-motion diamond for its minimum and the farthest corner for its maximum. For Béziers, the checker's quadrature length is a sum of positively weighted norms of linear maps. Convexity lets us evaluate the maximum at a product of corners and bound the minimum by a supporting plane. We also use the endpoint chord as a lower bound. For circular arcs we omit the upper bound. Passing these tests is inconclusive. Failure excludes a repair within these assumptions, including unchanged edge families and control counts.

Of 3,228 matched requests, 127 failed the isolated direction-preserving check and 77 failed even the freer bound. These 77 include 48 of 357 gathers, 10 of 312 ease requests and 19 of 2,559 equalities. No isolated obstruction was found on the 117 linear-screen passes. The closure checks were run only on the nine outside-budget cases without an isolated obstruction. At 36 of 62, the first category exceeds the threshold for testing a change in initial drawing. The [next experiment](panel-source-choice.md) uses only predicted panels and predicted rules to make this choice.

[Per-design categories](../reports/barrier_designs.csv) · [Stitch and design counts by operation](../reports/barrier_seams.csv)

## Reproduction

Use the [S42 environment](visual-seam-vote-results.md#reproduction) and the sealed [S43 scores](separate-role-vote-results.md#reproduction). All paths below refer to the private research server. Run each script first with `--first` and then without flags on fresh outputs. For replay of the published tables use the commands below.

```bash
s=experiments/structure
for stage in declared_projection projection_barriers
do
  "${cpu[@]}" "$s/$stage.py" "${args[0]}" "$star" "$paired" "$refs" --published
done
```

S44 revision 81ab3b3d produced receipts e75fe35c and 0d5fb61a. The 500 records matched revision 3e9d348f except for version stamps. The table revision dropped integer-only summaries for continuous scores. S45 revision 7bc4d0a0 produced receipts 51828999 and 7fe907fa. All individual records remain on the server.
