# S270. How much can a better optimizer recover?

[Plan](cross-motion.md) · [Bound](../experiments/structure/mobile_bounds.py) · [Evaluation](../experiments/structure/cross_motion.py) · [Designs](../reports/cross_motion.csv) · [Request lists](../reports/cross_motion_lists.csv) · [Overlap](../reports/cross_motion_overlap.csv)

On the [two frozen layouts with image commands](crossed-readers-results.md), 96 and 97 of 500 designs had all commands correct at the initial assignment. Of these, 78 and 80 already passed jointly. Each layout also had one cutting failure. Here we examine the remaining 17 and 16 designs with residual errors. The 3 mm command check uses reference receiver lengths. Passing it does not imply that either set of instructions is achievable on the generated geometry.

| Layout | Residual failures | Single request excludes | Further exclusions | Verified coordinates found | Unresolved |
|---|---:|---:|---:|---:|---:|
| Height | 17 | 11 | 2 | 2 | 2 |
| Marginal | 16 | 11 | 1 | 2 | 2 |
| Height, unfamiliar contours | 4 | 3 | 0 | 0 | 1 |
| Marginal, unfamiliar contours | 4 | 3 | 0 | 0 | 1 |

The two failure sets cover 22 distinct images. Eleven occur in both, eight with identical input geometry and lists. The 17 images with an exclusion in at least one layout therefore count only once each. Both layouts recovered the same two images. The Height coordinates already existed in [S252](height-curve-motion-results.md) for both Turn and Flex. For Marginal the search used both lists from the raw drawing. That search has access to the answer. Neither result changes the original generator scores. On new graphs neither layout produced a complete correct list, so this diagnostic has no support there.

## What the exclusions mean

We let shared endpoints and individual interior controls move up to 10 mm each in L1 from the raw drawing. Arcs may translate. Lines and Béziers retain their families and number of controls. For each edge we use a distribution over all corner combinations, up to 256 for a cubic. Adjacent edges share the same endpoint masses. For any allowed point displacements the product of their corner distributions is feasible in this relaxation. The weighted mean of corner lengths bounds length above by convexity. The lower supports use the evaluator's quadrature and speed directions. An edge reused in both lists has one length variable.

We checked the serialized dual multipliers against the finite variable boxes. Only a replayed lower bound above 3.00001 mm on maximum directed error counts as an exclusion. These are floating-point checks. The isolated screen uses the raw tangent and corner maximum for each edge. Further exclusions may come from stronger tangents as well as sharing, so they do not by themselves prove a conflict between two distinct seams. The per-case exclusion categories agreed for the issued and reference commands separately and for their conjunction. The two open cases per layout are neither proofs of feasibility nor evidence of impossibility.

**Decision.** With the original commands and drawing, at most four of the residual failures per layout remain recoverable under this motion model. Even that ceiling falls below the five-design threshold for a new blind retry. Prioritize initial generation. No bound here applies to changing the starting geometry, subdividing the curves or generating a different set of connections.

## Reproduction

Use the [S268 environment and archives](crossed-reader-replay.md) and [S252 trials and grades](height-curve-motion-results.md#reproduction). Keep case records, dual multipliers and coordinates on the server. The [driver](../experiments/structure/cross_motion.py) pins all parent receipts. Run from revision `153b80f7` or the same module versions.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_mobile_bounds.py tests/test_shared_endpoint_bound.py
run_motion() {
    taskset -c 27 "${cpu[@]}" -m experiments.structure.cross_motion "$star" "$paired" "$refs" "$@"
}
run_motion
run_motion --published
run_motion --full
```

For a completed run use `run_motion --full --published` to recompute and compare. The first eight and full receipts were `9c014633d2d9e1d598719c5204ec3e7259a532b3ce9815b14d7630556d7d7ed8` and `8cc8eb1655ff493a7ac954cc0373182d58e15c5a59076af9bf6fb4de11be20f9`.
