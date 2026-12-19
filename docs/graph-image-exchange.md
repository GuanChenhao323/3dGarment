# Can the image distinguish nearby sewing graphs?

The [frequency adjustment](structural-frequency-results.md) balanced the total number of panels while increasing absolute error. Before training a new planner, separate sensitivity to the image from a preference for one structural alternative on both images. This is a reference-assisted diagnostic on the 500 development images only. It does not generate a pattern.

## Comparisons set before scoring

Take each image as an anchor. Select comparison images by their reference multigraph alone. Exclude graphs isomorphic after arbitrary renaming, retaining loops, multiplicities and isolates. Use three disjoint comparisons per anchor when available.

* Roster changes the named set of panels.
* Partners keeps the panel set and changes which unordered pairs are active, including self-pairs.
* Multiplicity keeps both sets and changes only how many stitches join one or more pairs.

Minimize the size of the panel symmetric difference plus the sum of absolute multiplicity differences over named pairs. Average over all tied closest images, then over anchors. Include counts with no alternative or an unsupported reference state. Do not search farther when a closest match is unsupported. Report how often the two total counts agree. Repeat on 111 unfamiliar signed contours and 42 novel multigraphs, using the full comparison bank. Also examine anchors on which this fit's sealed Base graph was wrong. Multiple fits and reused alternatives are dependent observations.

## Score exchange

Replay Typed, Shuffled and Marginal at seeds 1212, 1214 and 1215. Require the archived objective, drawing actions and operations before interpreting any scores. Pool structural logits by log-sum-exp for each local category. A panel's category is its sewn degree or absence. A pair's category is its multiplicity including zero. Sum local log masses for the requested categories of a named graph. This composite score ignores compatibility of fine choices and is not a normalized graph probability. Report panel-only and pair-only contributions separately.

For images i and j with graphs A and B, compute u = S(i,A) − S(i,B) and v = S(j,B) − S(j,A). The anchor alone wins if u is positive. Both images choose correctly if both margins are positive. The correct assignment beats a swap if u + v is positive. Ties within 1e-7 count half for single and assignment accuracy and fail the strict joint check. Every additive preference for a graph independent of the image cancels in the assignment. As a negative control rotate **both** image indices by 250 while keeping graphs fixed. Include both images preferring the same graph. Do not infer physical identifiability from this association.

## Decision

Test each comparison separately. Require at least 40 scored anchors overall and at least 20 wrong-graph anchors per Typed fit. Call a comparison informative for training only if the mean assignment accuracy over the three Typed fits reaches 75%, exceeds its rotation by 15 percentage points, and reaches 65% among misses. Require the direction over rotation to repeat for Marginal. If the informative comparison has at least a 15 point gap between assignment and both-correct rates, test learning conditional contrasts between nearby training graphs. Prioritize Partners, then Multiplicity, then Roster to isolate relations on fixed panels. Where assignment itself fails the screen, examine the visual features or input ambiguity before adding structural losses. Do not use this diagnostic to choose a test checkpoint.

Use the original 16 pilot anchors with the same frozen bank before evaluating 500. Store per-anchor ranks, tied alternatives, scores and exclusions privately. Publish only aggregates and replay instructions.
