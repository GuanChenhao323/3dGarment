# Can either side of a splice keep its commands?

[Reader protocol](connected-readers.md) · [Predictions](../scripts/predict_connected_readers.py) · [Evaluation](../scripts/grade_connected_readers.py) · [Counts](../reports/reread_counts.csv) · [Paired changes](../reports/reread_pairs.csv)

**All eight exact unseen Distance contours needed changes inside at least one of the retrieved groups.** Even arbitrary corrections to the new joins could not recover every instruction on any of these eight.

![Whole-design role recovery and the effect of allowing all source combinations](../paper/connected_readers.svg)

## What can change on the same proposed pattern?

The [connected proposals](connected-donors-results.md) combine panels from two training patterns. We reconstructed each panel from the sealed source and cut recipe and checked boundary sizes in slots, addresses, flips and the order of crossing stitches. Each reader sees the query image. Graph uses the anonymous cyclic structure. Shape adds donor geometry normalized per panel. Metric adds absolute chord lengths and the contrast across the seam. Shift gives Shape the image 250 positions away without changing any proposal. These readers were fitted on the same 10,000 training programs as the retrieval bank. None sees a target pattern at prediction time. We used the frozen checkpoints and double precision. For every exact match, Graph reproduced the earlier result on the corresponding supplied graph.

For each list of 64 the evaluator can choose an entry with the reference. An entry needs one coherent correspondence to pass a column. Sewn drops free edges. Exact keeps every edge slot and flip. A role pass checks every operation type and the long side of each directed seam. Full adds the 3 mm command test on reference receivers. Neither checks actual sewn lengths in the reconstructed proposal. No autonomous selector or new solve was evaluated.

| Distance on 111 unseen contours | Sewn roles | Sewn full | Exact roles | Exact full |
|---|---:|---:|---:|---:|
| Copied | 12 | 5 | 0 | 0 |
| Graph | 8 | 4 | 2 | 1 |
| Shape | 7 | 4 | 1 | 1 |
| Metric | 10 | 4 | 0 | 0 |
| Shift | 3 | 2 | 1 | 1 |
| Shape on crossings only | 11 | 4 | 0 | 0 |
| Shape on internal seams only | 7 | 4 | 1 | 1 |

The same lists recovered 36 sewn orders and eight exact contours before checking the instructions. On the 42 with unseen multigraphs, Distance offered three signed orders and two exact contours. All strategies missed complete roles on these. The 42 are contained in the 111. On 500 images, replacing every command with Shape gained 23 and lost 45 sewn role hits, moving from 271 to 249. Intact with Shape reached 250. On the 111 the Shape counts tied at seven with one gain and one loss. The prespecified model development test failed.

Switching from Copy to Shape on **only the nearest intact donor** gained 21 and lost 16 sewn role hits (157 to 162), while full passes fell from 100 to 93. On all 64 intact entries the role counts instead went from 277 to 250. A list allows different commands on the same structural pattern to cover the same input.

## Where would the commands need to change?

We enumerate all cyclic maps of an exact connected proposal. Once a root is chosen, successor and partner determine all remaining edges. For each valid map count wrong roles once per stitch, including a reversed donor. A crossing-only repair is possible if any map has zero internal errors. An interior-only repair is possible if any map has zero crossing errors. These tests permit correct labels to be supplied freely within the region. The minimum total error always uses a single map. The [regional test](../reports/reread_regions.csv) agreed with explicit command substitution on a synthetic four-panel ring with rotational symmetries.

On the eight unfamiliar contours, five could be fixed by editing internal roles alone. Three needed both kinds of change. The sum of minimum edit counts was 65. One design needed two role changes, seven needed more. Changing only the join cannot fix any of the eight.

## How many exact alternatives existed?

[Predeclared ceiling](connected-alternatives.md) · [Exhaustive check](../scripts/audit_connected_alternatives.py) · [Design counts](../reports/alternatives_counts.csv) · [Join counts](../reports/alternatives_flow.csv)

We enumerated all 432,984 admissible joins before deduplication and the list cap. For each design we verified the original number of combinations, pruned candidates only by necessary counts and boundary sizes, and compared canonical contours. Where a new matching entry survived, its first representative and role score had to agree. The calculation keeps the original intact entries. It then permits the evaluator to examine other joins for a retained exact contour and finally any eligible join. The reference is used to compute an upper bound within this mechanism.

| Inputs | Allowed donor choices | Exact | All types | All roles | Full |
|---|---|---:|---:|---:|---:|
| 500 | Retained list | 319 | 239 | 230 | 139 |
| 500 | All versions of retained contours | 319 | 251 | 243 | 148 |
| 500 | All eligible joins | 323 | 254 | 246 | 149 |
| 111 | Each of the three scopes | 8 | 0 | 0 | 0 |
| 42 | Each of the three scopes | 2 | 0 | 0 | 0 |

On the 111, the 95,024 possible joins produced 110 exact matches across eight targets. All eight had several versions. Choosing the version and correspondence with the fewest role errors lowered the total from 65 to 49. None could be solved by arbitrary relabelling of just the crossing instructions. Within the 42, 18 exact matches on two targets still needed at least 18 changes in total. All 16 extra role successes across the 500 came from familiar contours. We stop developing donor selection for unfamiliar contours under the tested cuts, 32-source pool, matching rule and role precedence.

## Relation to generation

An exact match here means identical cyclic structure, without a test of curve positions or actual seam lengths. [PatternGSL](https://arxiv.org/abs/2606.24564) makes explicit stitch topology a generation target. [Wang et al.](https://arxiv.org/abs/2607.21213) recover seam correspondences given existing panels. Our experiment isolates operation and direction at those correspondences. It does not evaluate either system.

The [previous matched planners](typed-links-results.md) lost graphs when commands became part of the training objective. All three training arms used log-sum-exp over operations at inference. A remaining question is what happens if the same weights must commit to a single operation vector while choosing a connection. The earlier [agreement test](boundary-role-results.md) imposed consistency with panel roles, a separate constraint.

## Reproduction

Use the [connected donors setup](connected-donors-results.md#reproduction) and [frozen reader weights](cycle-shape-results.md). Keep the original source files and input order. The first three commands run the pilot and full experiment in a new private tree containing the upstream archives. On an existing installation run the two publication checks and the figure command.

```bash
twice scripts/predict_connected_readers.py "$features" "$paired" "$star"
twice scripts/grade_connected_readers.py "$paired" "$refs" "$star"
twice scripts/audit_connected_alternatives.py "$paired" "$refs" "$star"
nice -n19 "$py" -B scripts/grade_connected_readers.py "$paired" "$refs" "$star" --published
nice -n19 "$py" -B scripts/audit_connected_alternatives.py "$paired" "$refs" "$star" --published
"$py" -B scripts/plot_connected_readers.py
```
