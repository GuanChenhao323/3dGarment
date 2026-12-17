# Does importer loss account for the planner's failures?

This is a post hoc sensitivity check on the archived 500 development images. The [replay](native-flip-results.md) is already known. Keep the [seven-drawing study](contour-menu-results.md) fixed. Its drawings share one predicted topology. Keep the original groups including the 42 with previously unseen reference incidence and the 111 unseen signed contours. Do not recompute novelty against a training set in a different convention.

1. Recover the archived scores from the stored image plan. Require agreement with the earlier incidence and exact counts per design.
2. Replace only the reversal bits at common addresses. Compare ordered signed contours including and excluding free subdivision. Incidence and unsigned sewn order must stay constant.
3. Include all regenerated right_wrong addresses on the same archived contours using their normalized relative direction. Check that they use unpaired edges and that none of the original addresses changed. Report losses and gains separately at each level. No allowance, ease or gather target is imputed for these extra seams.
4. For the 94 drawings that passed both rule checks and reference checks under the selected vote, separately count those with a direction or inventory difference under the original geometric assignment. An isomorphism may select a different assignment.

If completing the inventory rescues a majority of the 36 incidence failures in the 42, prioritize rebuilding the label pipeline before further study of the planner. Otherwise keep modeling graph coverage as a separate problem. In either case verify original files before changing training or official scores. This exercise has no source-file, drape or independent test status.
