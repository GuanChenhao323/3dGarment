# An extra complete program did not yield more verified garments

The [blind image selector](bundle-neighbors-results.md) recovered 95 complete request sets on 500 generated Free drawings versus 94 for Typed. After applying the same solver to the same starting geometry, **joint successes fell from 76 to 74**. Joint success requires independent verification, recovery of every target request and compliance with the predicted requests. We retain Typed under the [execution protocol](bundle-projection.md).

## Execution on 500 development images

All arms used the same original image-generated panel outlines and stitch pairs. The original geometric match covered every stitch on 181 cases. The projection limits each vertex to 10 mm L1 movement from that drawing. We reused identical programs on the same initial drawing, leaving 904 new solves. All 500 outputs in each arm were valid. There were no generation rejections, instruction rejections or numerical solver failures. The Typed row replays the [original transfer experiment](typed-transfer-results.md).

| Selector | Full program | T2 | Strict | Verified | Self-compliant | Joint | Cut failures | Panel IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed | 94 | 112 | 85 | 80 | 147 | 76 | 72 | .74293 | .76746 |
| Fixed types | 93 | 110 | 83 | 79 | 147 | 73 | 72 | .74276 | .76972 |
| Joint selection | 95 | 114 | 85 | 80 | 144 | 74 | 75 | .74060 | .76770 |
| Shifted image | 90 | 115 | 86 | 82 | 143 | 73 | 74 | .74079 | .76501 |

Joint selection gained two joint successes and lost four against Typed. The paired difference was −0.4 percentage points. The 95% bootstrap intervals were [−1.4, +0.6] by design and [−1.36, +0.58] by signed contour group. Against both Fixed and Shifted, the increase was one design. Neither comparison had positive lower bounds. Independent verification gained two and lost two against Typed. Cutting failures increased by three, with no fixes. Mean panel IoU fell by .002331 (paired design interval [−.003383, −.001253]), exceeding the .002 tolerance. The paired mean F1 change was +.000245 (interval [−.005693, +.006225]).

## Following the changed instructions

| Full program status | Cases | Verified, Typed → selection | Joint, Typed → selection |
| --- | ---: | ---: | ---: |
| Newly recovered | 6 | 0 → 2 | 0 → 2 |
| Lost | 5 | 4 → 2 | 4 → 0 |
| Recovered by both | 89 | 72 → 72 | 72 → 72 |
| Recovered by neither | 400 | 4 → 4 | 0 → 0 |

Only three of the six newly correct request sets passed the reference length test after solving. Two also passed T2 and independent verification. Of five lost programs, two new drawings were still verified even though the predicted requests were incorrect. A geometrically acceptable result alone cannot identify the designer's instructions.

On 111 training-unseen signed contours only six drawings had complete initial correspondence. On 42 training-novel panel graphs none did. These subsets can overlap. None of the four selectors achieved a verified drawing in either subset. Changing requests on fixed geometry cannot supply the missing matches. No reserved-test or physical claim follows from this experiment.

[Scores](../reports/bundle_execution_scores.csv) · [Paired effects](../reports/bundle_execution_pairs.csv) · [Program transitions](../reports/bundle_execution_transfers.csv) · [Decision](../reports/bundle_execution_decision.csv)

## Replay

Use the [private environment](typed-links-results.md#replay) after the [sealed blind readout](bundle-neighbors-results.md#replay). The first command receives no reference input. The second checks the initial correspondence for changed drawings, replays the stored solutions and grades their final geometry. The summary uses the original 325 groups for the paired intervals. The final test file can run on the public aggregates alone.

```bash
twice scripts/project_bundle_neighbors.py "$star"
twice scripts/verify_bundle_neighbors.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/summarize_bundle_execution.py "$star"
nice -n19 "$py" -B scripts/summarize_bundle_execution.py "$star" --published
"$py" -B -m pytest -q -p no:cacheprovider tests/test_published_dimensions.py
```
