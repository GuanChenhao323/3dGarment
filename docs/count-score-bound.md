# S232. Can a single score weight recover the new orders without discarding the old ones?

The S231 image readouts reached signed orders that received no support from the nine votes. Replacing the first plan directly cost more correct orders than it gained. This diagnostic asks whether a *global scalar weight* can reconcile those two predictions. No new geometry, weights or images.

## Family and exact search

Use only Distinct on the same 500 designs. For each candidate let A be either the negative original Joint cost (`fine`) or the number of the nine votes supporting its stitch count. Let B be the frozen S231 Parts or Direct score, giving four families. For each family choose the earliest maximum of (1−w) A + w B on each image with the same w in [0,1] for everyone. Treat saved binary floating point scores as exact rational values. If a candidate's cost is less than the first by at most 1e−5, set it to the first cost, matching the original optimality tolerance. Fail on a larger discrepancy. Verify all endpoint decisions on every image. This is a change in relative weight only. Do not refit, standardize by design, use strata to select a weight or revisit the candidate bank.

Evaluate every pairwise crossing in the closed interval, endpoints and the open intervals between crossings. Include exact ties even when both sides of a crossing choose other candidates. Sweep only affected designs at each event. Check the running totals against direct recomputation at selected intervals. Record an independent upper bound allowing one weight per design. For each scalar family count the maximum signed orders and the best signed count retaining 100 complete programs, 29 unfamiliar signed hits, five novel graph signed hits and at least one signed hit among the 11 with zero votes. Also count how many of those 11 a weight can cover while retaining 311 overall signed hits. Retain the two limits and all failed designs in the accounting.

## Decision

If no scalar family can achieve 316 signed hits with these safeguards, stop tuning the relative weight. A best-case result over observed grades cannot be used to set an inference parameter. If feasible, only consider calibration with independently generated training predictions. If the independent per-design bound is itself small, changing evidence or the bank takes priority over a learned selector. This is a descriptive development bound. No selected weight or per-image choice is transferred to generation.
