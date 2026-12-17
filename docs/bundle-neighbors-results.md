# Image neighbors gained one full program on the fixed drawings

The [blind comparison](bundle-neighbors.md) used the same Free drawing and independently assigned geometric correspondences in each arm. Typed replays the original predictor. Fixed permits new numerical values under fixed Typed labels. Joint selection changes the whole instruction vector for a generated seam bundle. Shift uses a different image for neighbor ranking. The term Joint here refers to selecting types and numbers together. All four arms start from the same Joint structure planner.

| Selector | Correct families | Also directions | Also amounts | Full families | Also directions | Full programs | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed | 9,486 | 9,363 | 8,594 | 147 | 140 | 94 | 0 | 0 |
| Fixed | 9,486 | 9,363 | 8,619 | 147 | 140 | 93 | 3 | 4 |
| Joint | 9,171 | 9,023 | 8,647 | 130 | 123 | 95 | 6 | 5 |
| Shift | 9,102 | 8,950 | 8,600 | 128 | 116 | 90 | 3 | 7 |

The first three columns count individual instructions on 10,138 matched stitches. The remaining columns count designs out of 500. Complete geometric correspondence was possible on 181. Joint selection changed 344 programs, lost 315 correct families and gained 53 correct numerical requests including the required type and side. The six gains against five losses in complete programs satisfy the criterion for executing the solver. They give little evidence for a reliable benefit.

## Did the predicted vectors close the support gap?

Under reference-assisted signed maps, Typed, Fixed and Joint each recovered 70 programs out of 177. Joint gained two and lost two. On the 49 misses Joint fell from nine to eight. In the 21 family errors it recovered all families on one design and the complete program on none. The [15 programs attainable using training occurrences](signed-amounts-results.md) therefore remain a representation result. The current image retriever did not find them.

[Independent scoring](../reports/bundle_neighbor_geometric.csv) · [Signed maps](../reports/bundle_neighbor_signed.csv) · [Decision](../reports/bundle_neighbor_decision.csv) · [Projection protocol](bundle-projection.md)

## Replay

Use the [private paths](typed-links-results.md#replay) after the [numerical audit](signed-amounts-results.md#replay).

```bash
twice scripts/bundle_neighbors.py "${d[@]}" "$paired" "$star"
twice scripts/grade_bundle_neighbors.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/grade_bundle_neighbors.py "$star" "$paired" "$refs" --published
```
