# Preserving sewing order exposes a command-type failure on new graphs

[Protocol](ordered-instructions.md) · [Solver](../scripts/audit_ordered_instructions.py) · [Small exhaustive tests](../tests/test_ordered_instructions.py) · [Full table](../reports/orderedprogram_scores.csv)

On the 42 novel designs we allowed the evaluator to choose any of twelve predicted plans for each image. Thirteen images had a matching panel multigraph. Nine could also preserve cyclic sewing order and flips. **Only one of those nine admitted all required operation types.** That one could also preserve the donor but failed the numerical tolerance. No new-graph design had a complete compatible program in the bank. Changing names or omitting free-edge subdivisions cannot explain the failure.

## Reference-assisted opportunity

The original nine plans cover three training conditions and three seeds. The [regional triplet](regional-programs-results.md) adds three conditions at one seed. The evaluation may choose one candidate and alignment per design per column. Within a column, the same alignment has to satisfy every stitch simultaneously. All numbers below count distinct designs. The 111 and 42 are overlapping subsets of the 500.

| Designs | Plans | Graph | Sewn order and flip | Also type | Also donor | Also within 3 mm |
|---|---|---:|---:|---:|---:|---:|
| 500 | Previous nine | 380 | 366 | 277 | 257 | 127 |
| 500 | Regional three | 354 | 342 | 243 | 224 | 117 |
| 500 | All twelve | 398 | 381 | 295 | 272 | 131 |
| 111 unseen | All twelve | 55 | 45 | 18 | 17 | 5 |
| 42 novel | Previous nine | 11 | 9 | 1 | 1 | 0 |
| 42 novel | Regional three | 8 | 6 | 1 | 1 | 0 |
| 42 novel | All twelve | 13 | 9 | 1 | 1 | 0 |

## The effect of indexing

Across 500, complete program compatibility under unchanged names, indices, flips and boundary layout was 83. Allowing cyclic offsets raised this to 89. Allowing arbitrary panel names kept it at 89. Ignoring unsewn edge subdivisions raised it to 131, both with and without renaming. Thus 42 designs required the relaxed treatment of free edges to pass this check. The historical named-address score of 90 does not require the same free edges or sewing flips. The sewn-order test added 42 and lost one relative to that check.

These counts are optimistic for the chosen structural conditions. They give neither a geometric assignment nor an executable match without access to reference instructions. Relaxing cyclic order itself would be a different experiment.

## Exact check

Each panel supplies a cyclic successor. Every stitched edge also has a partner and a flip. Within a connected component, assigning one edge forces all other matches through these transitions. Reject repeated destinations and inconsistent assignments. For every possible starting image of the root edge, check the weakest agreement across its component. For each pair of components retain the best such level. Test for a perfect component assignment at descending agreement levels. A sum objective could conceal an unsatisfied component. The code rechecks all 6,000 ordered and full-boundary verdicts against the archived structural tests. Small examples exercise rotations, repeated components, loops, isolated panels, direction, amount and flips.

## Decision and replay

Of the 13 novel graph recoveries, the first losses after graph recovery were four to order or flip, eight to type and one to amount. On this split, 29 of 42 still lacked even a correct graph. The immediate [follow-up](ordered-bundles.md) asks whether the operation choices available on those same sewn edges contain the required types.

After the regional study use the [original shell variables](typed-links-results.md#replay). Run the first command on a new output directory. For existing results run the second.

```bash
twice scripts/audit_ordered_instructions.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/audit_ordered_instructions.py "$star" "$paired" "$refs" --published
```
