# S313. How far can rewiring go with a fixed boundary?

On the [S312](stitch-range.md) archived proposals and cohorts, use independent target information for a diagnostic only. For the combined set of candidates per design, ask a reference to choose a plan and a permutation of its panels. Ignore the planner vocabulary, roles, geometry, decoder limits and the positions of existing links. Allow replacing every stitch, including orientation. Only panel and boundary edge counts remain fixed. Count loops twice. Each boundary edge may be used once.

For the 500, 111, 42 and 26 and their subsets missing stitch count from the entire pool, report the following nested opportunities.

1. Same number of panels.
2. Enough boundary addresses in total.
3. Each reference panel can receive a distinct proposed panel with at least as many addresses as its stitch degree. Match sorted lists. Report the minimum number of extra edge slots, minimized over assignments and proposals. For a given assignment this is the sum of positive deficits. Swapping two inverted assignments cannot increase the sum since the marginal cost of higher demand is nonincreasing with capacity.
4. The multisets of boundary lengths measured in edges match. With arbitrary rewiring even the discrete free-edge arrangement can then be copied. This says nothing about actual panel shape.

Also intersect stage 3 with the *same* plan satisfying the S312 addition test. This is still optimistic about preserving old links. Recompute S312 counts per plan and verify each pooled row. Pilot eight cases then process all 500. Test the sorting shortcut by enumerating small assignments.

If fewer than half of the 23 novel misses can reach stage 3, prioritize panel and boundary generation. If a majority can reach stage 3 but fewer than half reach stage 4, distinguish graph repair from the need to regenerate boundary segmentation. If at least half reach stage 4, test image-driven reallocation on fixed boundaries before growing the inventory. No candidate selected using the target can enter an image-only comparison.
