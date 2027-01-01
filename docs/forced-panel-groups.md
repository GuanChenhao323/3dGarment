# S451. Can a proposed panel group restore a complete graph?

[S450](repeated-presence-results.md) found 17 of 19 wholly missing groups among the first three suggestions on 42 training-unseen multigraphs. We now measure whether the corresponding image-conditioned plans are useful before training any selector.

## Candidate generation

Reuse each of the 500 Height plans and the sealed S450 log odds. Rank groups containing at least two panel slots with every panel unselected, in descending order of mean panel log odds. Break ties by training group index. Take up to three distinct groups, independently. For each, forbid the skip option on every panel slot in the group. Keep all other decisions free under the original action limit, exact endpoint cover and Height objective. Recompute instructions by the original conditional readout. Keep solver failures in the lists. Do not supply reference names, counts, partners, roles or membership in a development slice. Rank one alone is an unconditional replacement control, with a missing or failed plan counted as a failure.

## Grading and decision

On the frozen 500 and nested slices of 111, 42 and 26, grade the original and each alternative independently. Report gains and losses of first choice versus Height. For each prefix including Height, count designs where at least one plan matches the multigraph, signed sewing order, discrete contour or named program. Require a single plan for simultaneous criteria. These are separate reference-assisted availability bounds. Also report how often the ranked proposal is a genuinely missed group and how often forcing that group fixes a graph or signed order error. Track count errors and displacement of other required panels.

The primary diagnostic is the number of the 34 Height graph failures on the 42 that have a correct alternative. Advance toward a selector only if there are at least three recoverable graphs and at least two additional signed orders there. Otherwise distinguish a wrong candidate from a true group which still leaves the wrong number of panels or stitches, wrong incidence or wrong order. Do not count upper bounds as generation results or as evidence of correct continuous geometry. Run eight and replay before 500 and replay, on one CPU thread.
