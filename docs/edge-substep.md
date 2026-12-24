# Does an edge correction survive the rest of the substep?

The [first-contact check](crossing-update-results.md) found edge contacts in all persistent integration crossings. Test a local intervention in disposable replays of the six source garments. Keep the sealed CPU simulator, 25 mm mesh, virtual adjacency exclusions, sewing schedule, collision thickness and body settings. Select the single substep using the prior trace. Run the first design before the full set. Keep the two conditions separate. This experiment knows the affected time and tests a one-step effect only.

## Interventions

Repeat the original trajectory to the selected integration update in three independent runs. Require exact agreement on the start and integrated positions and verify the unmodified end against the original pair set. Use **all** nonlocal face pairs intersecting immediately after integration. Classify each using only its start and integrated positions. Exclude vertex contacts and uncertain events from the correction, keep them in evaluation, and count them. Merge duplicate contacts of the same two undirected edges. Use no information from later stages to choose a contact or strength.

1. Leave the integrated positions alone.
2. Restore the four endpoints of each selected contact to their start positions.
3. At the interpolated first contact, compute material coordinates on both edges and their common unit normal oriented toward the incoming side. At the integrated positions, request the simulator's self-contact thickness along this fixed normal between those material points. Apply one unilateral inverse-mass-weighted projection per contact. Average simultaneous corrections per vertex. Cap each displacement at the maximum integrated travel among the selected endpoints in this substep, the same maximum distance as restoration. Fix immobile vertices.

Return positions to the solver precision. Continue all ordinary stages, including vertex contact, stopping at velocity update. Check the entire mesh after intervention and at the end. Record old pairs removed and new pairs introduced, including those outside the contact set. Report terminal persistence of the original integration pairs and the other terminal pairs, movement, and the change in mean seam separation. No acceptance filter, extra iterations or parameter search.

## Decision

On the five designs with persistent integration pairs with the body, count a clean improvement only if all such pairs disappear, no new terminal pair appears anywhere, and mean seam separation rises by at most 0.1 mm at substep end. Retain the sixth design as a safety check. At least three improvements and no new terminal pairs on any of the six justify a longer replay. Prefer the directional projection only if it also beats restoration on the number of clean improvements. Otherwise prefer restoration if it passes. If only projection passes, test it in a longer replay. If neither passes, keep the original solver and identify whether the problem is immediate failure, later recurrence, newly created intersections or seam motion. The no-body repetition is descriptive. Event selection by endpoint intersections misses pass-through events and does not certify a collision-free path.
