# Generate alternative plans at distinct stitch counts

The [image proposal audit](interface-split-results.md) found no correct stitch count in either list on 72 of 159 selected failures. This test uses the original Joint image logits, vocabulary, structural feasibility rules and first proposal. No extra fitting or target information enters proposal generation. Compare to the archived [Original, Presence and Degree lists](degree-coverage-results.md). Use the same four-plan output budget. Report search work separately.

## Best plan at a new count

Keep the original first action stream. Partition the remaining positive stitch counts into two intervals on either side of that first count. In each nonempty interval minimize the same additive Joint cost with the count row of the original exact-cover constraints restricted to that range. Maintain a queue of interval minima. Append the least costly plan, split only its interval around its count, and continue until there are four plans or no remaining solutions. Ties favor the smaller interval lower endpoint. Retain the original score cap expansion and 2,000 node limit per solve. Stop and retain the certified prefix on a limit. Never omit a design. Each selected count consumes a different slot. Recompile all actions and check objective order and distinct counts. Verify the lower envelope against all four archived Original candidates and the choices already considered. Record calls, stops and ranges. Equal candidate counts need not mean equal compute.

Predict the same training-table instructions as the earlier Original control. First replay eight cases. Seal the 500 predictions before using reference declarations. Keep IDs, action streams and lookup outputs private. No shared dataset writes or image reads.

## Decision

For all 500 designs compare any-of-four hits on both counts, graph, signed sewn order, exact contour, and complete named instructions under one signed correspondence. Replay the earlier Original control. Also report the 111 unfamiliar contours, 42 novel graphs and 159 selected count misses. For signed order, count net gains over Original and Degree, paired design intervals (10,000 draws, seed 1212), and hits outside the two banks of the earlier audit. Distinguish original count coverage from original signed coverage. Keep all additional search failures in the denominator.

For a selector experiment require at least five more signed orders than **each** of Original and Degree across 500, a strict increase over both on the 111, at least one new signed order outside the previous union on the 159, and no loss in total complete programs versus Original. If signed gains miss these requirements, examine what the new counts displaced and whether the right count without a compatible neighborhood is the limiting case. This is list coverage using references. No single-output or geometry claim follows.
