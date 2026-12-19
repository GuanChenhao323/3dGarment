# Balanced alternatives recover missing graphs, but the votes do not select them

[Protocol](port-components.md) · [Proposals](../scripts/draw_port_components.py) · [Checks](../scripts/grade_port_components.py) · [Tests](../tests/test_port_components.py)

**Keep the original blind prediction.** On the 42 development images with novel sewing graphs, the proposed rule corrected none of the Typed graph errors and spoiled two successes. On all 500 the same rule corrected 14 and spoiled 15. The signed-contour bootstrap interval for the difference was −2.26 to +2.00 percentage points. It also lost two complete ordered programs.

## Which changes were feasible?

When comparing the base plan with another feasible plan, each edge whose use changes contributes exactly two opposite changes in the mask and stitch balance equations. Connecting the affected choices separates the entire edit into independently balanced parts. Swapping just one part can introduce a combination absent from training. If two pairings exchange partners on the same occupied edges, the changed links must stay together even when no mask changes. The length limit and the existence of a stitch still need to be checked separately.

Across 500 Typed plans, 32,000 retrieved training examples yielded 56,138 individual changes before deduplication. There were 23,272 distinct component changes within designs. Of these 19,671 passed the graph-change and global checks. Of the 70 autonomous switches, 50 differed from all 64 retrieved whole assignments. This latter count is local to retrieval. [Search counts](../reports/portedit_search.csv)

## Single prediction and four-plan coverage

Each triple below is panel multigraph / oriented order / complete ordered program. Oriented order retains flips and cyclic sewing order while ignoring free-edge subdivision. Whole uses an entire training plan or the original. The four-plan rows use references to select the best result for each column separately. All 42 novel designs had the maximum four candidates for each ranking.

| Method on 42 | Typed | Shuffled | Marginal |
|---|---|---|---|
| Original | 5 / 4 / 0 | 6 / 5 / 0 | 8 / 7 / 0 |
| Component score | 3 / 2 / 0 | 5 / 4 / 0 | 5 / 5 / 0 |
| Shifted votes | 2 / 1 / 0 | 4 / 3 / 0 | 6 / 5 / 0 |
| Whole | 5 / 4 / 0 | 6 / 5 / 0 | 6 / 6 / 0 |
| Four by component score | 8 / 7 / 0 | 10 / 8 / 0 | 10 / 9 / 0 |
| Four by summed loss | 9 / 7 / 0 | 12 / 9 / 0 | 13 / 10 / 0 |
| Four by mean loss | 9 / 7 / 0 | 12 / 9 / 0 | 11 / 10 / 0 |
| Four by Whole | 5 / 4 / 0 | 6 / 5 / 0 | 8 / 7 / 0 |

[All denominators and methods](../reports/portedit_scores.csv) · [Paired changes and intervals](../reports/portedit_effects.csv). The ordered program check includes the type, direction and independent 3 mm tolerance. It precedes drawing. The named graph used to diversify the proposals can still include isomorphic patterns. Novelty is defined relative to training multigraphs.

The summed loss ranking crossed the precommitted opportunity threshold on Shuffled (+6 graphs, +4 orders) and Marginal (+5, +3). This justifies a [trained selection experiment](port-ranking.md). On the 111 unfamiliar contours, the same Typed menu admitted only three complete ordered programs versus two originally. Even perfect selection within these four cannot recover complete programs on the novel subset. Investigate the eventual choice of instructions separately from the selection of sewing graphs.

For replication use the [Typed study variables](typed-links-results.md#replay) and the original seed 1212 fit after the ordered-instruction study. Run `twice scripts/draw_port_components.py "${d[@]}" "$paired" "$star"` then `twice scripts/grade_port_components.py "$star" "$paired" "$refs"`. Use single full invocations with `--replay` and `--published` respectively on a completed archive. The full receipts begin 3ae76264 and acf394a9.
