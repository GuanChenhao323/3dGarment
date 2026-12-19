# Can images select the five-bit command?

[Registered comparison](scale-reader.md) · [Prediction](../scripts/predict_scale_reader.py) · [Independent grade](../scripts/grade_scale_reader.py) · [All counts](../reports/scale_reader.csv) · [Paired transitions](../reports/scale_effects.csv)

**No reliable gain over the class prior.** Each development image had three autonomous Typed outputs. We kept every output's panel slots, edge masks, stitch addresses, operation types and donor sides. Only the numerical scale of each varying bundle could change. Original used class medians. Fixed used the archived continuous interval estimator. Both replayed exactly at every command and at grading. The five-bit decision maximized the learned image-weighted mass of training intervals containing one of 32 values. Uniform counted each training occurrence equally. It still used the image-generated structure and roles. Shift replaced only the scale reader's image with one 250 ranks away. Round snapped Fixed to its nearest menu entry in log space.

| Scale decision | Complete ordered programs per 500, seeds 1212 / 1214 / 1215 | Pooled complete | Pooled named complete | Correct named instructions |
|---|---|---:|---:|---:|
| Original | 113 / 112 / 112 | 337 | 211 | 24,533 |
| Fixed | 115 / 114 / 115 | 344 | 216 | 24,609 |
| 3 bits | 112 / 113 / 113 | 338 | 217 | 24,588 |
| 5 bits | 115 / 115 / 116 | 346 | 217 | 24,605 |
| Uniform | 117 / 115 / 116 | 348 | 219 | 24,598 |
| Shift | 110 / 109 / 110 | 329 | 203 | 24,469 |
| Round | 113 / 113 / 113 | 339 | 212 | 24,597 |

The denominator is 500 distinct images with three repeated predictions, or 42,798 reference instructions pooled. The primary check allows renaming and ignores free edges while retaining cyclic sewn order and flips. It requires every operation, side and number to agree at 3 mm. Named scores keep the original addresses. No drawing or solver score enters these counts.

Relative to Original, five bits gained 21 complete plans and lost 12. The mean difference across seeds was +0.60 percentage points, with a paired 95% interval of [−0.60, +1.80] by image and [−0.38, +1.66] by signed contour group. Relative to Fixed it gained three and lost one. It beat Shift by 17 but lost two net to Uniform (one gain, three losses). A wrong image can hurt without the right one helping over the prior. None of these comparisons estimates performance on untouched inputs.

**Where the new graphs failed.** On the 111 unfamiliar contours every method recovered 2 / 2 / 1 ordered programs. On the 42 unfamiliar panel multigraphs every method recovered zero. The [archived structural checks](../reports/intmetric_novel.csv) show that only 4 / 4 / 3 of these 42 plans preserved the ordered structure and zero also recovered all operation types. A scale decision alone therefore had no opportunity on that subset. The [28 of 42 capacity result](ordered-dictionary-results.md) allowed the reference to select all structural and role decisions as well. Comparing these as two inference methods would misstate the experiment.

**Decision.** The paired image interval includes zero and Uniform scored higher. Stop the scale-only branch before geometric execution and retain Original. A method targeting new graph recovery must address the generation of structure and operations together.

## Reproduction

Use the server paths, environment and one-thread CPU command in the [dictionary replay](ordered-dictionary-results.md#reproduction). Preserve the [archived training, continuous choices and grades](interval-neighborhood-results.md). The blind stage consumes original generated slots, training intervals and embeddings. The grader verifies the sealed full prediction digest before accessing targets. The arrays of ranks 001–008 and 113–120 must replay in the 500-image run.

```bash
base="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
args=("$base/project_6eb8869/full/features" "$data" "$base/project_6eb8869/full/fit" "$base/plain_fb1ddfe/full/fit" "$star")
twice scripts/predict_scale_reader.py "${args[@]}"
twice scripts/grade_scale_reader.py "$star" "$paired" "$refs"
```

On a completed installation replace each `twice` with `"${cpu[@]}"` and append `--published`. Per-design choices, training observations and predictions remain private. The two public tables contain aggregates.
