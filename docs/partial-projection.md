# Can a partial drawing keep useful corrections?

S184 development protocol, before executing either policy. Use the same [500 images](blind-panel-retention-results.md), generated operations and sealed projected vertices. Run Program Emitted and Geometry Procedure. Count all generation rejections as zero successes and zero shape scores. Use the eight-case prefix before all cases. Leave held-out E1 untouched.

## Choices without the reference

Keep the original projection whenever every generated request is satisfied (directed residual at most 3 mm). Otherwise each moved vertex has two choices, its raw position or its projected position. Use both endpoints of each edge on both sides of every operation including self stitches. Shared moved vertices must receive one consistent decision. No new coordinates, rematching, rule changes, or access to independent grades during selection. Preserve the 10 mm movement bound. Compare both controls from S182, full projection and whole-drawing Own.

* **Component** groups requests transitively by shared moved vertices. Keep a group's projected vertices only if every request there passes after projection and at least one failed before.
* **Minimum** minimizes total Euclidean travel from the raw drawing summed over moved vertices, subject to every request satisfied after projection remaining satisfied. For each protected request enumerate at most 16 endpoint choices. Forbid each violating assignment with a binary linear inequality. Use sorted vertices and a single HiGHS solve with zero relative gap. Unresolved requests may improve or worsen. The all-projected vector is feasible. Abort on a solver or replay discrepancy.

Recompute all nonlinear residuals. Check Component against the corresponding source for each request and Minimum against the protected set. For a genuinely mixed drawing, return to raw if the generated drawing fails structural or cutting checks or introduces a degenerate edge under the original solver check. Record this separately. Existing full projections and raw drawings keep their archived outcomes including failures. Archive chosen vertices, counts, guard decisions and remaining violations privately before loading target geometry.

## Paired readout

Reuse [fixed-address grades](retention-seams.md) for unchanged endpoints. On mixed drawings repeat independent transfer on the raw drawing, original checker, rematching, directed tests, F1 and IoU with the same code and commands. Cross-check projected scores on the pilot before pooling. Keep original matched seam repairs and harms, whole T2, Verified, Joint, own pass, cut failures, F1 and IoU. Report paired differences against both controls including repair minus harm per input. Bootstrap whole designs 10,000 times with the existing seed 1212. Intervals describe development data.

Advance a policy for further testing only if Program recovers at least half of the missing net repairs (at least 148 total), gains at least .003 stitch F1 over full projection, has fewer cutting failures, loses at most .001 mean IoU, and does not reduce T2, Verified, Joint or own counts against full projection. Require Geometry net repairs above 61, no F1 loss and no fewer Verified or Joint outcomes than its full projection. Report both policies regardless. If both meet these conditions, prefer the larger Program net repair count, then F1. This concerns allocation of motion on existing outputs. It cannot establish a gain from learned instructions over lookup.
