# A wider late projection recovers 48 of 57 early gains

[Protocol](timing-radius.md) · [Scores](../reports/timing_radius.csv) · [Paired transitions](../reports/timing_radius_pairs.csv) · [Hard replay](../reports/timing_radius_causes.csv) · [Code](../experiments/structure/timing_radius.py)

![Pass counts for all 177 exact plans and the 57 newly passing with early instructions](../paper/timing_radius.svg)

For each design we used a radius large enough to include the final Full drawing, with a minimum of 10 mm. The center was the original predicted closure. Wide ran the same late solver with this single change. Full (Early in the figure) used the reference instructions before closure and then a 10 mm solve around its new drawing. Both have access to reference instructions. The radius given to Wide is also privileged.

| Arm | Length passes | With cutting | Cut failures | Violating seams | Mean peak (mm) | IoU | Chamfer (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Late | 106 | 102 | 15 | 316 | 4.88 | .787421 | 14.285 |
| Wide | 161 | 152 | 14 | 62 | 17.20 | .783402 | 15.317 |
| Full | 169 | 159 | 16 | 25 | 19.24 | .787758 | 14.215 |

All 177 eligible designs reproduced their original 10 mm solution steps and checks. No solve failed. Wide gained 50 combined passes over Late with no losses. It fixed 259 of 3,927 seams and broke five. Compared to Full, Wide gained two combined passes and lost nine. On the 59 designs with incomplete original geometric correspondence, the three counts were 13, 42 and 45. Everything here uses the [fixed alignment](closure-timing-results.md). An independent match may still fail.

## Nine remaining differences

Among the 57 early gains, 48 passed under Wide. The other nine had at least one failing seam despite passing the cut check. Hard minimum-radius replay found feasible length solutions for all nine. Two required a larger radius under the late restrictions. Of seven in range, four minimum-radius witnesses failed cutting and three passed. A failing witness leaves other choices open. The hard replay allows 0.00001 mm numerical slack and never changes a score.

For these 57, Wide averaged .754873 IoU and 15.234 mm Chamfer against .763901 and 14.288 mm under Full. Early construction retained more shape on average, with larger actual peak movements. The common envelope covers final vertices only. Late still restricts stitched chord directions and curve support motion. Full changed the starting geometry. The remaining differences cannot identify an effect of timing alone.

**Decision.** Include the enlarged-radius control when discussing the benefit of early instructions. The original 10 mm limit remains in all autonomous comparisons. No radius from this diagnostic is available to the generator.

At commit 3ed089d7 run `experiments/structure/timing_radius.py ROOT PAIRED REFS` after the [timing and displacement archives](closure-timing-results.md). Append `--published` with the reports present to verify the frozen rows. Render the figure with `python -m paper.plot_timing_radius`. Full receipt `cf9f644ba9acf8ac6825001bdf0ad806ae7857473e41db1a5392f668b0cafacc`.
