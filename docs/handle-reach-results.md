# Limited reach of curve control changes on 8B drawings

In the [predefined diagnostic](handle-reach.md), 51 distinct images contributed 69 previously excluded complete outputs. We replayed every saved initial residual on complete drawings. Both adapters generated their own panels and joins. The independent declarations were used for the bound only.

| Generator | Inputs | Rejected | Complete | Excluded before | Still excluded with native handles | Still excluded after cubic elevation |
|---|---:|---:|---:|---:|---:|---:|
| Geometry | 500 | 26 | 141 | 37 | 37 | 35 |
| Program | 500 | 32 | 126 | 32 | 32 | 31 |

Of 154 previously excluded joins, all remained excluded with native handles. Elevation left 22 of 24 equalities, all 19 ease joins and 101 of 111 gathers excluded. Only three distinct images could benefit at the design level, below the five required for another solver. Their remaining pairs each have a feasible length witness in isolation. This does not prove joint feasibility, cut validity, correct predictions or successful rematching. No score is upgraded.

## Bounds

Use the same positive-weight quadrature as the independent checker. At each quadrature point the derivative is linear in the controls. A weighted sum of norms of these derivatives is convex, so a maximum is attained at a product of control diamond corners. For the lower bound choose a vector of norm at most one per quadrature node and replace each norm with its dot product with this vector. This yields a linear function of the controls. Subtract the sum of each control radius times the infinity norm of its coefficient from the value at the original controls. Any such direction field is valid. A constrained minimization supplies directions and an attainable upper bound on the minimum. Its convergence is unnecessary for exclusion.

For each edge we obtain an outer interval for exclusion and an inner interval attained by continuity. We relax cross-seam coupling and compare the two directed inequalities on each pair. All original excluded pairs use disjoint endpoints within the pair. There were no ambiguous classifications. Circular arcs and incident vertices remain fixed. Cubic elevation preserves parameterization and any admissible native displacement by convex combinations. Movable handles permit bending but retain a pointwise 10 mm L1 displacement limit. The conclusion does not extend to adding knots, moving arcs or regenerating geometry.

[Outputs](../reports/handle_designs.csv) · [Seams](../reports/handle_edges.csv) · [Distinct images](../reports/handle_decisions.csv)

After the [endpoint study](free-seam-bounds.md), use the same validation and head folders.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
h=(nice -n19 "$py" -B scripts/audit_handles.py "$validation" "$head")
"${h[@]}" --first
"${h[@]}"
"${h[@]}" --published
```
