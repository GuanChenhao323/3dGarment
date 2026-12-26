# S242. Allocate a fixed number of replacements across structures

The [exhaustive comparison](exhaustive-joins-results.md) found 17 attainable signed orders on 42 new graphs, split between serial and connected edits. Only eight serial and five connected hits appeared at 64 edits in [S239](connected-replacement-results.md). Can distributing the same slots across different structures improve what a generator offers and which layout it selects?

## Blind generation

Use the S239 images and initial Joint plans. Reuse the original 32 aligned training neighbors, without target structures, operation labels or coordinates. For each family take one edit from each distinct training action stream per round in neighbor order. Interleave the Serial and Two iterators, starting with Serial, continuing with the other when one is exhausted. Stop after 4,096 combined attempts or exhaustion. Enforce the same 40-panel, 320-action and live-pointer limits. Keep the host and up to 64 different replacements per bank. Deduplicate exact cyclic contours including free edges and flips, permitting panel renaming. Use the same underlying edits in three orders.

- Mix uses the original interleaved order.
- Total groups by number of stitches.
- Profile groups by the sorted numbers of sewn edges on individual panels. Include isolated panels and count a self-stitch twice. An edit across an intact interface preserves the degree of every panel in both pieces. A serial join also preserves whether each edge is sewn because the two live counts match. Thus these keys are available before compiling geometry.

Visit buckets in first appearance order. Take one new legal contour from each bucket per round until the bank fills or cannot grow. Compare with the two unmixed S239 banks. Keep 4 and 64 replacements plus the same first proposal. Record counts of accepted proposals and distinct profiles. Report search effort separately from the output budget.

## Single choice

Use the same nine frozen action streams as [S230](count-vote-results.md). For each bank including both controls, choose the candidate whose degree multiset occurs most often among the nine streams. Break ties by the number of exact signed-order votes, then exact contour votes, then earliest position with the host first. A count-only selector uses the modal available stitch count, then earliest position. Only image-conditioned predictions vote. Save each candidate, source edit, votes and single choices before grading. No estimator training. This is an ensemble using additional inference relative to Joint first.

## Evaluation and decision

Run eight blind cases and verify replay before extending to all 500. Use the S239 independent matching criteria and the same 111 unfamiliar contours and 42 new graphs. Include every initial plan. At each budget report reference-selected upper bounds and both autonomous selectors on graph, signed order and exact contour. Check every unfamiliar hit against the applicable S241 attainable sets. Report paired gains and losses with 95% intervals resampling generated first plans 10,000 times at seed 1212.

For further ranking work require Profile at 64 to cover at least 11 novel signed orders, to strictly exceed Mix and Total there, and to retain at least Serial's 13 exact unfamiliar contours. To consider drawing the single Profile choice, require at least five more signed plans on 500 than every other bank's degree vote and Joint first, strictly more novel signed orders than first, and no loss on unfamiliar exact contours compared with first. An interval containing zero leaves the advantage inconclusive. If a broader bank fails to improve the choice, decompose which newly available orders were supported by any voter before proposing another selector. Do not tune these rules against reference hits.
