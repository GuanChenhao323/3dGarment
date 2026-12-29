# S253. Limit relative edge deformation on the same image-generated drafts

Development only. Use the frozen S245 [Height archive](height-drawings-results.md), in its original order. No access to references in selection. Preserve every original contour, assignment and directed command as input. Compare predicted requests, the training lookup (mode) and forced equality on each drawing. Each policy starts with its own original 10 mm projection. Keep it when it meets every request. Otherwise retry from the **raw** vertices with a single 30 mm L1 cap, including curve support, around those raw coordinates. This is a separate wider-budget study. The cap rounds up the [earlier blind construction](blind-radius-results.md) mean maximum move of 27.073 mm. No extra projection or change of correspondence is allowed before grading.

## Paired objectives

Both retries require every emitted instruction within 2.99 mm simultaneously. Retain sewn chord directions, curved edge shapes up to uniform positive scale, free straight-edge rotation, closure, projection floors, and minimum lengths as in the [boundary solver](../scripts/free_boundary_lengths.py).

* Move minimizes total L1 vertex motion.
* Relative penalizes the largest change of any edge vector divided by its original size. For original chord d and endpoint motions u and v, minimize max over edges of ||u − v||₁ / max(10 mm, ||d||₁), plus 0.001 times mean vertex motion divided by 30 mm. The floor limits the influence of short segments. The small motion term breaks near ties. This is a geometric penalty, not a cloth strain model.

On infeasibility, numerical failure, degeneracy, a new cut defect versus either raw or archived output, or any actual request above 3 mm, retain the archive. Save proposals and failure states. Count every input. Seal eight, replay, then seal all 500 before scoring. Recompute movement and request errors, retain raw reference assignments, rerun the independent rematch for every changed result, and check losses as well as gains. Check all 111 unfamiliar contours and 42 new panel multigraphs separately.

## Decision

Compare Relative predicted against Move predicted, archive predicted, Relative mode and Relative equal. Also compare Move predicted against Move mode. Report paired differences with 10,000 signed contour group resamples. Promote Relative only with at least five additional joint passes over **each** of Move predicted and Relative mode, no fewer independent verifications than either or archive predicted, no more cutting failures than archive predicted and at most .002 loss in each mean IoU and stitch F1 versus archive predicted. Use whole-cohort point estimates for this development decision. Report the maximum relative distortion and actual movement on common accepted proposals. More self-consistent drawings alone cannot support promotion. This experiment isolates allocation after generation and cannot fix unsupported topology or establish the reserved T2 result.
