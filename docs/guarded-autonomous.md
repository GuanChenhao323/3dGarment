# Can iterative projection help an autonomous generator?

The [fixed-plan diagnostic](panel-shared-motion-results.md) met the registered threshold for testing the solver on generated requests. Use the existing 500 paired 8B development images in order, with subsets of 111 unseen and 42 novel designs. Keep rejections, no matches and failed solves. Run eight first. The reserved test is unchanged.

## Prediction before grading

Use each drawing's own addresses, geometry and operations. Primary comparison is Program with emitted requests. Also test Program and Geometry with procedure lookup and with equality, each against its own archived one-step projection. Give each the same two starts, budget and acceptance test. Keep original solutions on rejection, failure, empty requests, existing success at 3 mm, or an edge interval excluding success. Otherwise start the [iterative solver](panel-shared-motion.md) once from raw and once from the archived output. Save both traces and the first linearization result. Accept only a complete solution to the generated requests that passes T1, pin, displacement and degeneracy checks. Keep the smaller maximum vertex L1 displacement from raw, breaking ties in favor of the raw start. Without an acceptable candidate keep the old output. Store all selections before reading independent labels or subgroup membership.

## Outcomes and decision

Regrade changes against the original correspondence and an independent post-solve rematch. Check against the full evaluator on the pilot and the first three changed designs per arm if available. Retain archived scores for identical outputs. Report self-satisfaction separately from independent verification and joint success (also requires full rule recovery). Count paired gains and losses, repairs and harms, T1 failures, T2, contour IoU and seam F1. Use the existing grouped bootstrap for development contrasts. Report how often a first linearization alone attains the requested tolerance before cutting checks.

Advance guarded projection in the primary pipeline only with at least three extra joint successes on all 500, no loss in total verified or T2 passes, no increase in total harms or T1 failures and at most 0.001 mean loss in either fidelity measure. Otherwise retain the original baseline. If accepted changes lack independent agreement, inspect rule recovery and correspondence before further optimizing the solver. If most unsuccessful requests fail the interval test, target construction before projection.
