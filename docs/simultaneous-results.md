# A closed drawing can execute the wrong instructions

[Protocol and comparison](simultaneous-closure.md) fixed in 6b55b935. All 500 development images retain the frozen model's own contours and stitch plan at the input to the decoder. Both algorithms start with the same unclosed chord vectors. Fifteen image generations fail before closure. The analyses below include all 500 images and report seam counts on 485 valid drawings. No reserved test examples enter these counts.

![Final seam mismatches and their causes](../paper/simultaneous.svg)

## Simultaneous construction

Stack the trial chords in a vector $d$. A matrix $H$ sums the two coordinates of the chords around every panel. A diagonal matrix $W$ repeats the initial chord length twice per edge, with a floor of 1 mm. Set

```text
R = W Hᵀ (H W Hᵀ)⁻¹
x = d − R H d
P = W − R H W
```

The rows of $H$ have disjoint support, so the small inverse is diagonal. The first point $x$ is closed, and $HP=0$. The inverse weights in the squared change penalty allow longer chords to move more. For every predicted gather, set $f = L_D/r - L_R$, using the actual lengths of the two curves. For equality use the same expression with ratio one. The model keeps Bézier handle offsets and signed circular sagitta fixed as chords rotate and resize. It uses the derivative of the 24-node quadrature for Béziers and the analytic arc derivative for circles. Tests compare these derivatives against finite differences and the pattern decoder.

At linearization point $z$ form the seam Jacobian $J$. Take one correction

```text
b = f(z) + J (x − z)
K = J P Jᵀ
δ = −P Jᵀ (K + λ I)⁻¹ b
```

Here $z=d$ on the first step and $z=x$ thereafter. The ridge is one billionth of the largest diagonal of $K$ floored at one. The decoder tries the full correction then six halvings and accepts only a decrease in the sum of squared nonlinear residuals with chord lengths at least 0.1 mm. If the first tangent step fails, retry at the closed point. It allows eight linear solves, stops early below 0.0001 mm maximum residual and checks loop sums to 0.00001 mm. Integration restores the mean vertex position of each panel. The independent checker uses its original 3 mm threshold on decoded curves. There is no general convergence or cutting guarantee.

The older [two-pass decoder](panel-vectors.md) sets individual length targets and subsequently balances each panel. The [new decoder](../scripts/simultaneous_closure.py) leaves both lengths of each pair free subject to their relation. This comparison also changes the compliance weights and number of iterations. It tests the complete decoding policy, without isolating those individual changes.

## Fixed correspondence audit

The [address audit](../scripts/audit_simultaneous.py) replays the final solve for both decoders on all 13,078 generated stitches. It separately checks the same 8,983 matched addresses assigned on the original Prior drawings. No new match can enter this latter score. A pinned edge can cease to be the closest match after closure, so these results cannot substitute for independent whole-design rematching.

| Readout | Initial own violations, two-pass → joint | Final own violations | Final pinned violations | Mean maximum shift from Free, mm |
|---|---:|---:|---:|---:|
| Equality | 458 → 0 | 96 → 0 | 1,095 → 1,090 | 42.0 → 49.9 |
| Separate | 301 → 0 | 101 → 0 | 978 → 977 | 30.8 → 37.8 |
| Coupled | 312 → 0 | 112 → 0 | 986 → 984 | 30.7 → 38.2 |
| Measured | 300 → 0 | 109 → 0 | 1,027 → 1,021 | 30.0 → 37.6 |

[All counts](../reports/simultaneous_pinned_scores.csv) include all attempted designs. Shift is the mean across accepted designs of each design's largest L1 vertex displacement from the independently closed Free drawing **before** the final solver. The last solver has a separate 10 mm L1 budget relative to the respective initial drawing. The improvement in executing instructions comes with larger initial changes.

For Separate the number of designs satisfying every emitted request rises from 410 to 485 before projection and from 469 to 485 after it. On pinned references the simultaneous construction initially repairs 23 seams and breaks three relative to two-pass. After both final solves the [paired difference](../reports/simultaneous_pinned_changes.csv) is one repair and no new violations. On 111 unseen target graphs, including 11 rejected generations, both have 238 errors on 2,156 fixed matches after projection. Coupled and Measured use matched heads with different supervision. The 37 fewer pinned errors for Coupled are descriptive and do not imply that all designs improve.

## How much shortening would reconciliation require?

This diagnostic was motivated by the fixed-address result. Keep the generated request and the independently transferred instruction for one pair. Let the new raw seam lengths be $x,y$ and the current ones $X,Y$. Each instruction gives two half-planes. For instance a gather on the first side requires $|x/r-y|≤3$. Directed ease gives $x/(1+c)-3≤y≤x+3$. Use the operand order of each operation.

Write all bounds as increasing affine lower and upper functions of $x$. Every lower line $m x+b$ and upper line $n x+d$ with $m>n$ implies $x≤(d-b)/(m-n)$. The smallest such bound gives the greatest feasible $x_*$, since all inequalities hold at the origin. The smallest upper value there gives $y_*$. All upper lines increase, so no feasible pair can exceed either coordinate. When no bound exists, both coordinates can increase without limit. Otherwise the least possible worst-side fractional shortening is

```text
max(0, 1 − min(x* / X, y* / Y)).
```

This is exact for the isolated two-length problem. It lower-bounds the required shortening in a valid drawing because it ignores closure, shape, cost, topology interactions and all limits on lengthening. A zero bound does not mean both current lengths are satisfactory. The [unit test](../tests/test_seam_scale_conflicts.py) checks feasibility against the existing linear program at five thresholds for both operand orders.

| Separate conflict | Violations | Require over 10% shortening | Require over 50% |
|---|---:|---:|---:|
| Same donor, different ratio | 615 | 513 | 388 |
| Missed gather | 206 | 197 | 169 |
| Extra gather | 138 | 134 | 129 |
| Reversed donor | 18 | 18 | 18 |
| Total | 977 | 862 | 704 |

[Error types](../reports/simultaneous_conflict_types.csv) are mutually exclusive. Of the 234 designs with a pinned violation, 227 have a pair requiring over 10% shortening. Restricting attention to 181 designs with complete **Prior** correspondence leaves 213 such pairs among 255 violations. See [threshold sensitivity](../reports/simultaneous_conflict_scores.csv). These are conflicting instructions at fixed addresses. The counts cannot identify whether the underlying error came from the predicted intent, the generated structure, a geometric assignment, or noisy harvested labels. The test uses the reference and is unavailable at inference.

## Reproduction

Use the same private archives as [geometry controls](geometry-controls.md#reproduction), including the 500 original development outputs. Vec, Signed and Controls are the full draw directories for panel vectors, signed feed and geometry controls. Base and Grade are the full grade directories for panel vectors and geometry controls. Root is a new directory under the user's home. All processes are single-threaded. Use completed stages in place.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH"
for flag in --first ""; do
  python -B scripts/draw_simultaneous.py "$Vec" "$Signed" "$Controls" "$Root/draw" ${flag}
done
for flag in --first ""; do
  python -B scripts/audit_simultaneous.py "$Vec" "$Signed" "$Controls" "$Base" "$Grade" "$Root" ${flag}
  python -B scripts/check_simultaneous_conflict.py "$Base" "$Root" ${flag}
  python -B scripts/grade_simultaneous.py "$PAIR" "$REF" "$Vec" "$Signed" "$Controls" "$Grade" "$Base" "$Root" ${flag}
  python -B scripts/summarize_simultaneous.py "$Root" ${flag}
done
python -B scripts/plot_simultaneous.py
python -B -m pytest -q -p no:cacheprovider tests/test_simultaneous*.py tests/test_seam_scale_conflicts.py
```

The independent grading code matches each drawing again, checks T2, cutting and re-matching stability. The summary checks its own per-design counts against the fixed-address audit and bootstraps 10,000 samples of complete designs with seed 1212. The fixed-address findings above leave this primary comparison open.
