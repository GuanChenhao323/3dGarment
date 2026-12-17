# Image voting improves contour counts but misses the added graphs

The [registered comparison](incident-votes.md) uses one standardized image descriptor for each design and the same 32 training neighbors for Separate and Joint. Sum is the earlier nine-head baseline. Filter keeps its costs and requires training support for each local combination. The two voting rules add independent and joint votes respectively under that same restriction. All selectors use generated options. Only the grader sees which targets have new graphs.

| Rule | Valid / 500 | Both counts | Graph | Oriented | Exact topology | Graph gains / losses vs Filter | Novel graph / 42 | Novel oriented | Added / 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sum | 500 | 341 | 332 | 317 | 191 | 0 / 0 | 7 | 5 | 0 |
| Filter | 499 | 341 | 332 | 317 | 191 | 0 / 0 | 7 | 5 | 0 |
| Separate | 499 | 332 | 325 | 314 | 196 | 7 / 14 | 6 | 5 | 0 |
| Joint | 499 | 339 | 330 | 317 | 198 | 6 / 8 | 7 | 6 | 0 |

[Counts by population](../reports/incident_votes.csv) · [Decisions](../reports/incident_vote_gates.csv). One novel design became infeasible under all three restrictions and remains in every denominator. It was outside the 23 reachable graphs. There were no solver limits. The anonymous graph metric retains self loops and multiplicities. Oriented additionally checks sewn order and direction. Exact preserves the free edge subdivisions too. None measures vertex coordinates.

Joint gained one and lost one novel graph against Filter. All 12 added targets still missed at least one of the two counts. The extra seven exact topologies overall were insufficient for the prespecified decision. Neither vote advances to drawing. The change in scoring affects both the grouping and number of terms. These development results do not rule out learned joint prediction or address the effect of executing a predicted sewing instruction.

The next comparison should isolate whether image features distinguish training-supported alternatives for the same panel. A useful control would predict the mask and partner multiplicities separately with the same feature extractor and training budget, then compare against a joint classifier. Keep the original menu as fallback on an unsupported combination. Further work on this branch requires evidence that joint prediction distinguishes the competing combinations before another full decode.

## Replay

Use the [private environment](typed-links-results.md#replay) after [second-choice decoding](second-choice-results.md#replay). Only the first two commands require new archives. The blind command reads training targets and precomputed image predictions. It has no validation reference argument. The grader checks alignment to the original Sum output and its frozen evaluation.

```bash
twice scripts/incident_votes.py "${d[@]}" "$paired" "$star"
twice scripts/grade_incident_votes.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/grade_incident_votes.py "$star" "$paired" "$refs" --published
```
