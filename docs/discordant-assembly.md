# Does independent verification track assembly on the same generated pattern?

In the [8B transfer study](paired8-transfer-results.md), the Program generator emitted coordinates, pairings and commands. Replacing the commands with a procedure learned from the training set and re-solving on the identical draft changed which designs were independently verified. We already showed [one of these cases](paired8-transfer-results.md#one-assembly-under-four-conditions). Include **every** disagreement on the development set. Compare the emitted and procedure projections only. This is retrospective analysis after seeing the first example. The other six pairs provide a check on its relevance.

## Population

Inspect the frozen analytic and transfer flags for ranks 001–500. Require precisely five Emitted-only and two Procedure-only designs, with identical membership for analytic verification and retention on both CAD and rest mesh. Require a common Program draft and original stitch addresses. Keep each original projected coordinate array and metadata placement without fixes. No new solves or case substitution. Use the first previously unassembled pair in rank order as the pilot, then the remaining five plus the archived example. Reuse the archived trajectories and require equality of the mesh and initial state on reconstruction. If a counterfactual projection or mesh is missing, report the failure and retain that design in the denominator.

## CPU protocol

As before, Warp CPU, generated placement, procedural body, cotton configuration, 25 mm triangulation, 240 frames, no static stopping and 300 s per simulation. Process one simulation at a time. No alignment, fitting or manually specified body transformations. For each saved trajectory reconstruct vertex and triangle identities and replay contact, strain, seam-gap and penetration diagnostics. Retain simulation failures and incomplete trials. Archive hashes and trajectories in the private study. Publish summaries only.

## Comparison

First report completeness, convergence and number with no nonlocal triangle intersections at frame 239. Compare the final count of intersecting triangle pairs in the verified and unverified versions within each design, excluding pairs incident at a shared virtual seam vertex. Also show counts at initialization and frame 40, final mean and maximum seam gap, 95th percentile absolute strain, number of vertices inside the body, vertical drop, and mesh sizes. Report lower, tied and higher counts, medians of the paired differences, and summaries excluding the original example. Separately show Emitted versus Procedure. Treat mesh sizes and signed drop as descriptive only.

This does not compare overall generation success, and assignment to the verified condition is not randomized. A consistent decrease in intersections would motivate testing matched connectivity to separate triangulation from panel motion. Otherwise do not use the single example to argue for collision reduction. In no case infer physical sewability from convergence or from these seven cases.
