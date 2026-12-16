# Which predicted gather decisions matter on complete designs?

We observed a [19-design net difference](plan-rule-outcomes.md) between Separate and Equal on both geometric verification and joint success. Eleven net verifications came from a single signed contour graph. These are previously analyzed development designs. We now test how much of the difference requires predicting the numerical ratio. A [previous comparison](structural-closure.md) used Plain plans and a different reference anchor.

## Common drawing

Use all 500 generated Conditional plans. Reuse the raw vectors, curve controls, placement, image representation, Free head and generated stitch pairs. Compare four policies before closure, followed by the same vertex projection capped at 10 mm L1 per vertex.

* Equal uses equality on every stitch.
* Fixed keeps the gather decisions and donors of Separate and sets every predicted ratio to 1.10.
* Local predicts donors and median log ratios from the local mask and stitch contexts in the same 10,000 training designs. It uses neither the entire action sequence as a lookup key nor the development image beyond its effects on the generated plan.
* Separate predicts both donor and ratio from the image and the generated plan.

All four use equality for non-gathers. None can represent an explicit ease interval. Freeze before scoring, require byte-equivalent replay of the two original solutions on ranks 1–8 and 113–120, and reuse a result only for the same design and identical requests. Count all failures. Record initial assignments, independent verification, full reference recovery, final self-compliance, T2, IoU and stitch F1. Measure instruction recovery and geometric compliance separately on nonmodal reference gathers using the same initial Separate addresses for all methods.

## Decision

The primary contrast is Separate versus Fixed on joint success. Fixed versus Equal tests gather selection and direction together at a default ratio. Local tests whether a simple structural reader suffices. Trace all 26 gains and seven losses in verification relative to Equal and check how many of the gains each simpler policy also achieves. Keep the full denominator for each method. The group that gained verification is a descriptive post hoc subgroup.

Report paired differences by image and 10,000 cluster resamples of signed target contour graphs, seed 1212. Treat learned amounts as supported for whole designs only if the cluster intervals favor Separate over both alternatives on joint success and its verification count is at least as high. Otherwise keep the alternatives in the main comparison and restrict any numerical claim to endpoints where a difference is observed. If gains are limited to specific target graphs or gathers with ratio 1.10, focus subsequent work on transferable intent and tests with independent design changes. Neither this test nor graph-aware diagnostics alter the 2,000-image reservation.
