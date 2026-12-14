# Which gathers can share a parameter?

We reuse ranks 113–500 of the [anonymous image experiment](role-amount.md) on development data. A single number per garment cannot express all gather requests on 163 of 268 designs with gathers. We test whether the arrangement of edges reveals reusable variables, and whether a shared value estimated from the model's predictions meets the original requests. These are different tests.

## A certificate for each design

For a target ratio t and reference receiver length R in mm, a proposed value p gives a request error of R |p/t − 1|. At 3 mm tolerance, the acceptable values form the closed interval [t − 3t/R, t + 3t/R] intersected with [1.1, 3]. A group admits one shared value exactly when its intervals intersect. This tests declarations with a fixed reference length. Geometric feasibility after moving vertices requires a separate check.

To find the fewest values over all partitions, sort intervals by right endpoint and select that endpoint whenever the current interval has no selected point. Every selection covers its interval, and all selecting intervals are disjoint. The resulting feasible solution and matching lower bound certify optimality. We use rational arithmetic on the stored decimal values. For a 0.01 grid we take the ceiling of the scaled lower endpoint and the floor of the upper endpoint before the same sweep.

The [minimum counts](../reports/gather_parameter_minimum.csv) across 388 designs are 120 without gathers, 105 requiring one value, 88 requiring two, 35 requiring three and 40 requiring at least four. Across 2,039 reference gathers, the minimum summed over designs is 579. Six designs cannot meet tolerance on a 0.01 grid even with separate variables. Three more need additional variables on that grid.

## Predicting shared slots

The [training script](../scripts/learn_gather_bindings.py) labels two gathers positive when their program ratios are numerically equal. Of 285,237 within-design pairs in the 10,000 training designs, 104,575 are positive. Equality provides weak supervision. Shared provenance or an intention to edit the edges together would require separate evidence. [Intent2CAD](https://arxiv.org/abs/2611.03449) motivates distinguishing a parameter's current value from its behavior under edits.

The 62 features compare donor and receiver neighborhoods, cyclic distance, flip, panel counts and four rounds of edge neighborhood refinement. Geometry, interval widths, names and numerical ratios are excluded. A two-hidden-layer network (64 and 32 units) trains for 16 epochs with binary cross entropy, AdamW and seed 1212. At a threshold, each gather lists itself and all predicted neighbors. Two slots share an index only when their lists are identical. This avoids merging the ends of a chain through an uncertain middle edge. The index references a mutable scalar. Expanding the independent version must reproduce the original instructions.

### Reference incidence and roles

| Grouping | Variables | Feasible designs / 268 | Feasible among 163 requiring multiple values |
|---|---:|---:|---:|
| Whole garment | 268 | 105 | 0 |
| Role-aware connected components | 798 | 174 | 69 |
| Donor panel | 1,219 | 214 | 109 |
| Directed panel pair | 1,673 | 268 | 163 |
| Learned 0.50 | 742 | 250 | 145 |
| Learned 0.95, primary | 1,051 | 266 | 161 |
| Learned 0.99 | 1,238 | 268 | 163 |
| Independent | 2,039 | 268 | 163 |

The primary threshold saves 622 variables relative to directed panel pairs. It meets the registered 95% capacity threshold, including 68/69 designs with gathers on unseen topologies. The [simple controls](../reports/gather_parameter_groups.csv) also permute interval identities 128 times per design, holding group sizes fixed. On multi-value designs, directed panel pairs average 116.5 feasible designs after permutation, down from 163. These controls use reference roles and connectivity. The [learned results](../reports/gather_bindings.csv) measure whether **some** values could work.

### Generated incidence and roles

[Blind prediction](../scripts/bind_generated_gathers.py) groups all emitted gathers before looking at correspondence. Each group takes the median predicted ratio, averaging the two middle values for even counts. [Scoring](../scripts/grade_gather_bindings.py) keeps all 388 designs including 17 rejections. On the original closed geometry, only 570 of 1,706 predicted gathers have a matched reference gather with the correct donor. These span 164 designs. The groups below include erroneous predictions even when only their correctly addressed members contribute to capacity. In particular, a spurious edge can connect two components.

| Method | Emitted variables | Groups touching correct addresses | Feasible / 164 | Correct / 570 | Gains | Losses |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 1,706 | 570 | 164 | 172 | 0 | 0 |
| Directed panel pair | 1,496 | 453 | 164 | 169 | 7 | 10 |
| Learned 0.50 | 783 | 271 | 160 | 158 | 12 | 26 |
| Learned 0.95 | 1,019 | 309 | 163 | 162 | 10 | 20 |
| Learned 0.99 | 1,187 | 356 | 163 | 165 | 9 | 16 |

At 0.95 the median changes 759 instructions on 161 designs. All correct-address gathers pass on 42 designs, up from 41. Whole-pattern rule recovery remains 41/388. On unseen topology, 14/101 correctly addressed gathers pass both before and after, with three gains and three losses.

The [loss trace](../reports/gather_binding_trace.csv) finds 46 mixed groups containing 68 correctly addressed gathers at 0.95. Eighteen of the 20 losses are in clean groups. Each lost instruction belongs to a group with a feasible common value. Recomputing medians from correctly addressed members alone keeps all 20 losses. This reference-assisted diagnostic changes no membership. The result implicates value estimation even when a common value exists.

Reusing exactly equal numbers within each design would require 1,381 distinct constants without changing any predictions. Splitting the primary groups at every numerical disagreement would require 1,520 variables. The smaller 1,019-variable result trades off request accuracy. We retain the independent values for projection. Before changing the solver, test a group-level estimator against exact-value reuse and the independent predictions on identical addresses.

## Replay

Start from [role and amount](role-amount.md#replay). Set B to a fresh directory under the user's home directory. Run on one CPU thread. Only the aggregate tables are public.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
both_stages() {
    nice -n 19 "$PY" -B "$@" --first && nice -n 19 "$PY" -B "$@"
}
both_stages scripts/gather_parameter_groups.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$B/groups"
nice -n 19 "$PY" -B scripts/learn_gather_bindings.py "$PAIR" "$B/model" --small
nice -n 19 "$PY" -B scripts/learn_gather_bindings.py "$PAIR" "$B/model"
both_stages scripts/bind_generated_gathers.py "$PAIR" "$B/model" "$Z/draw" "$B/blind"
both_stages scripts/grade_gather_bindings.py "$PAIR" "$B/model" "$REF" "$Z/draw" "$Z/graded" "$B/blind" "$B/grade"
both_stages scripts/trace_gather_bindings.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$B/blind" "$B/grade" "$B/trace"
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{gather_parameter_groups,learn_gather_bindings,gather_parameter_tables}.py
```
