# The two penalties tied on whole designs

[Protocol](shared-budget.md) · [Scores](../reports/shared_budget_scores.csv) · [Paired intervals](../reports/shared_budget_pairs.csv) · [Decision](../reports/shared_budget_gate.csv) · [Feasibility by stage](motion-stages-results.md)

We changed the loss for drawing the neutral pattern. Independent allowed each sewn edge to use the full budget at either end. Shared accounted for common endpoints. Both used identical training labels, schedules and image-generated actions at inference. The 128-design pilot reproduced Free's weights. In the last of 18 epochs on 10,000 training cases, the shared bound exceeded the separate bound on 885 designs under the Shared model. No training pair was skipped. The 500 development designs all produced valid drawings and solver outputs.

| Training | Complete | Signed verified | Signed Joint | Cutting failures | T2 | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 111 | 87 | 80 | 181 | .740994 | .769419 |
| Independent | 186 | 112 | 88 | 83 | 181 | .741521 | .773956 |
| Shared | 187 | 112 | 88 | 78 | 183 | .741439 | .773078 |

**Retain Free.** Shared gained three signed verifications and lost three against Independent (0 percentage points, paired 95% interval −1.0 to +1.0). Signed Joint also gained three and lost three. Shared eliminated 14 cutting failures and introduced nine. Against Free, Shared gained three and lost two signed verifications (+0.2 points, −0.6 to +1.0). Neither new training loss established a whole-design advantage. The registered rule required strict gains over both baselines.

## Why a successful projection can miss the design

After sealing both archives we matched the independent grades to the feasibility results by prediction hash and rank. The actual projection satisfied the executed requests on exactly the same designs as the self-compliance flag in the grade file for each of the three models. Among 478 such Shared designs, **292 lacked complete initial correspondence**. Only 112 passed signed verification and 88 met the additional Joint requirements. For Free these counts were 292, 111 and 87 among 475 self-compliant results. This comparison is descriptive. Failure to match can arise from an incorrect plan or the spatial assignment of the drawn edges.

We cross-checked the 292 Shared cases against the [original structural audit](vector-correspondence-results.md). The first difference was both counts in 80, stitch count alone in 79 and panel count alone in two. Another eight differed in panel incidence, two in sewn order and six in orientation. The remaining 115 preserved signed order and free runs. Of these, 58 differed in free-edge subdivision and 57 matched the exact discrete structure. Thus 159 had a stitch count mismatch that moving vertices cannot remove. On the other hand, the 57 exact cases illustrate why a failed geometric match need not mean an incorrect discrete plan. We did not change the evaluator.

Among 59 exact contour plans lacking complete matches under Free, each new loss recovered four complete matches. Shared verified one of those designs, Independent none. Across all 177 exact plans each method verified 76. On 111 unfamiliar contours signed verification fell from three to two for both new heads. None recovered a complete match on the 42 novel graphs. The next method needs to address missing or misplaced partners upstream of projection.

## Replay

Use the [private inputs](redraw-replay.md) including the completed Joint predictions. Run on one CPU thread. The training programs verify existing weights on replay. The other commands below verify sealed runs. For a fresh run omit `--published` and add `--full` to the motion stage command.

```bash
python -B -m experiments.structure.train_shared_budget "${d[@]}" "${heads[0]}" "$rc/small" "$vec/small" "$star" --small
python -B -m experiments.structure.train_shared_budget "${d[@]}" "${heads[0]}" "${heads[1]}" "${heads[2]}" "$star"
python -B -m experiments.structure.draw_shared_budget "${d[@]}" "${heads[@]}" "$star" "$paired" --published
python -B -m experiments.structure.grade_shared_budget "$star" "$paired" "$refs" --published
python -B -m experiments.structure.motion_stages "$star" --published
```

Training code `486d6e38`. Drawing and grading code `d43f859b`. Feasibility analysis `0d51d379`.

| Archive | Pilot SHA-256 | Full SHA-256 |
|---|---|---|
| Fit | `05d9e5caa902ecf999aecbad0a8a7eb7b773f357f84c3c8faf81c9c6b5f60c75` | `27f6bc228b568bc1d0bfee43414ad01dc83b877e663ef1f51ad72f3c84768df1` |
| Predictions | `13a81757aedf2d9f057e6b293ebdf951ccf436331d1ad737b6d5f9627fa1e77a` | `e0d917700f8968170efa5467cb8f7dd1f29dc4aeba867d340e914ea29bd975a6` |
| Grade | `53a37f3dcf0ae4db9879a01aff8d07841dd267628355e3b16a89c89598b35624` | `0fed6d4d2f357ddfe0be4cde05fd1f8726dc3a5a1b6a14e456d42c6685e5ec98` |
| Stages | `382d4f2e42d6510f5c5c3040bfe7db9523578a1542f89e9f84fbbcf51436305b` | `1f91d3eb75163713841a9107c3952a6ce4e97187fbf2e59255b836a91ee352e4` |

To verify the archives and reproduce the overlap counts without fitting or grading again, run `python -B -m experiments.structure.verify_shared_budget "$star"`.
