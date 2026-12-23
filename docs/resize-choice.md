# S113. Can a generated drawing protect every relation supported by its initial lengths?

The [S112 comparison](resize-guard-results.md) found 50 disagreements between guarded equality and the full emitted program on the raw verified parents. One could obtain 748 successful edits only by knowing which output to take. The following development study uses the same 58 verified parents from 500 inputs and all 888 proposals including 20 unavailable spans. The eligible mask was chosen using independent checks. No selection rule here receives per-edit success, reference instructions, the 50 indices or any diagnostic solution. Compare the two previously solved edits with guarded equality G and a reader R, first Emitted then Lookup. No extra decoding, solving, displacement or changes to the edits.

## A conditional guarantee

We apply the [robust optimization principle](https://web.stanford.edu/~boyd/cvxbook/bv_cvxslides.pdf#page=110) to the [existing vocabulary](../sewable/core/constraints.py) with tolerance t = 3 mm. For positive initial seam lengths a and b, keep the set of all legal commands that pass on that pair. Each command is tested on the same addressed curves with new lengths x and y. Check both donor orientations. We model recorded binary64 lengths as rational numbers, using exact comparisons at thresholds.

* If |a − b| ≤ t, equality remains possible. Require |x − y| ≤ t.
* For ease put q = 1 / (1 + allowance). The parent satisfies b − a ≤ t and q a − b ≤ t. If b − a ≤ t and h = min(1, (b + t)/a) ≥ 2/3, all q from 2/3 to h remain possible. The largest residual at the edit occurs at h. Require y − x ≤ t and h x − y ≤ t.
* For gathering put q = 1 / ratio. Intersect [(b − t)/a, (b + t)/a] with (0, 10/11]. When nonempty, the largest absolute affine residual is attained at a boundary, or approached as q goes to zero. Require h x − y ≤ t and y − l x ≤ t at the upper and lower endpoints. Including the closure at zero preserves this condition.

The intersection gives a finite list of linear inequalities in lengths. Each represents a possible requirement or its limiting value. Passing every inequality is necessary and sufficient to keep **all** parent-compatible commands within tolerance. A violation can contradict a possible alternative even if the actual command passes. The test is conditional on a valid starting seam, fixed correspondence, the above vocabulary and length arithmetic. Cutting, fit and dynamics are separate. A certificate for an edit requires a nonempty set per seam, an available edit, preserved pin, the movement cap, clean cutting and all inequalities. Use a separate score for each violating seam, the maximum positive excess among its inequalities. Sum over seams. Guard against the implementation's floating-point length evaluation by checking that every certified edit independently passes during grading.

## Selection

Reuse the initial eight eligible parents as a pilot and seal choices at every input before joining the grades. Fixed G and R provide controls. Every other rule checks cuts first. Break exact ties toward G.

* Fallback prefers G if G meets its own requests. Otherwise take R if R meets its own requests, else G.
* Motion takes the lower total movement outside the pin.
* Robust takes lower summed worst excess, then lower movement.
* Reader first takes the lower excess under the reader's program, then lower movement.
* Protected is primary. Prefer a certified result, then the lower excess under the reader's program, then lower summed worst excess, then lower movement.

Rank by exact recorded lengths for the robust score. Round summed reader excess in mm to nine decimal places and movement to micrometres. Compare Protected with G, R, Fallback, Motion, Robust and Reader. Cross the two Protected selectors with their respective readers. Report success counts, changes, mean parent-weighted movement over common successes, counts of chosen G and R winners and grouped paired intervals by parent and named graph as in [S110](pinned-resize.md). Include incorrect choices, rejections and both-failed cases. Check the original G, Emitted and Lookup totals. Stop on any false certificate. Without false certificates, require at least five net gains over G, more successes than Fallback, and no higher parent-weighted movement on shared successes than G to favor Protected. If the certificate is too conservative, distinguish the loss of coverage from the ability to select correctly, without tuning on these edits.
