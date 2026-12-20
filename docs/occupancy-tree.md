# Can nearby images tell us which panels and contacts belong together?

[Continuous contacts](continuous-contacts-results.md) found frequent differences in the number of distinct panel pairs. The [operation forest](bundle-forest.md) acts after the structure is fixed. Here interactions enter the choice of structure. The [donor bank](connected-donors-results.md) supplies only the indices of 64 training images for each query. Keep every option and the exact port cover from Typed Sum 1212. No copying a donor pattern, validation labels, new image fit or tuning.

## Fixed procedure

Record binary presence of each panel and each distinct external panel pair in the same order as the retrieval bank on 10,000 training rows. Drop constant columns. For identical or complementary columns keep their first representative, with panels first. This removes duplicate votes while allowing all original variables to change independently in the cover. Use a maximum spanning tree of empirical binary mutual information over representatives, breaking ties by increasing original index pair. Omit zero information edges.

For a selected edge and a bank of rows add 0.5 to each of its four cells, then add log joint frequency divided by the product of the smoothed marginal frequencies (log of the ratio) to the original plan score. Sum over the fixed edges with unit weight. Local uses the 64 neighbors. Shift uses the same bank for the image 250 ranks away with wraparound. Global uses all training rows. Unary adds just the log smoothed single-variable frequencies from the 64 neighbors once per representative (one pseudo-count per state). Base adds nothing. These are decision scores that can reuse evidence in the logits. Each arm retains the original typed readout. Linearize each pair with one continuous AND variable over the two binary skip choices. Require an optimal feasible solution within 2,000 search nodes. Keep failures as misses.

## Decision

Seal pilot predictions for ranks 1–8 and 113–120 then all 500 before reference scoring. Check each original objective and operation against the archive. Test the modified solver against enumeration. Primary outcome is anonymous panel multigraph recovery on 111 unseen contours. Report the 500 and nested 42 novel graphs, panel, external pair and stitch counts, signed order, free slots and instruction recovery, gains and losses and paired contour bootstrap intervals. Inspect the original 76 count misses only after prediction.

Advance Local to more fits only if it gains at least three net multigraphs on the 111, beats Shift, Global and Unary there, preserves multigraph counts on 500 and 42 and preserves signed-order full instruction hits on 500 and 111. Otherwise distinguish lack of changes from destructive overcorrection. Development only. This evaluates structure before solving coordinates.
