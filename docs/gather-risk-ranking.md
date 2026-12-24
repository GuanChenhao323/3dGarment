# S131 • Do unconstrained lengths distinguish false gathers?

The [hard ease veto](ease-veto-results.md) removed only eight of 2,477 requests. Keep the 500 image-only plans. Compare four rankings of the emitted gathers without new solving or tuning. Use the first eight images to check features, then recompute them in the full pass. Freeze all rankings before scoring. Since global budgets use the complete pool, pilot positions can change. Store scores separately from selection.

* Weak uses one minus the Separate posterior for the emitted direction.
* Interval uses total probability of equality or either direction of ease before the attachment mask.
* Geometry uses the unconstrained vector head's two length estimates in millimetres before polygon closure. For requested donor d, receiver b and ratio r, rank by |d − rb| / sqrt(1 + r²) minus |d − b| / sqrt(2). This is the extra Euclidean correction required by the predicted ray versus equality.
* Joint uses the sum of the within-pool fractional ranks of Geometry and Interval, equally weighted, high disagreement first. Break ties by image rank then stitch index. No target enters ordering.

Select the highest 5%, 10% and 20% of all predictions by each score, rounded down. The primary comparison uses 10%. Selection is across the development batch. This retrospective screen does not define an online threshold. Record original geometric matches by role, including unmatched. For designs compatible under signed sewing order, compare the requested and equality closures on one common legal map. Count (i) selected false gathers whose own reference becomes excluded only under predicted closure, (ii) selected true gathers whose reference is rescued only under predicted closure, (iii) selected true gathers with nonmodal reference amount. Optimize net (i) minus (ii) directly over common maps. No credit for an incompatible design. This isolates addresses. It does not assume removing a subset reproduces all-equal geometry.

Advance a length-based ranking to actual redraw only if its 10% lower net exceeds zero and the upper net of both probability controls, with no higher upper count of selected nonmodal gathers than Weak. Otherwise inspect whether any ranking has net-positive evidence, and avoid selecting a threshold from the secondary budgets. Historical grade data are used only after rankings are stored.

Run `python -B experiments/structure/rank_gather_risk.py "$star" "$paired" "$refs"`. Append `--published` for replay.
