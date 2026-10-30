# R3 solver — constraint projection and editing

Package `sewable/solver` (agent S). Version: `sewable.solver.SOLVER_VERSION` (`solver-1.1.0`; 1.0.1 makes soft rows part of step acceptance and convergence; 1.1.0 adds
`move_budget = 'fail' | 'report'`, `SolveResult.exceeded_move_budget` and the report-mode `diverged` guard, D-006), written into every
`SolveResult.version`. Supersedes the week-0 projection Π in `sewable/_prototype/repair.py` (same minimum-norm
step; now driven by the constraint graph instead of stitch types, with mirror elimination, dimension/dart/tangent
rows, an active set for ease, a dependency neighbourhood, unsolvable-set reports and editing operators).

## Public API

```python
from sewable.solver import SOLVER_VERSION, SolverConfig, SolveResult, solve, residuals, jacobian
solve(pattern, graph, cfg=None) -> SolveResult
residuals(pattern, graph, cfg=None) -> {constraint_id: signed residual}
jacobian(pattern, graph, cfg=None) -> (J, var_index)          # var_index.rows labels the rows
from sewable.solver.neighbourhood import solve_local            # what solve() runs when cfg.local_first (default)
from sewable.solver.edit import apply_edit, safe_eval           # apply_edit(pattern, graph, edit, cfg=None, solver_fn=None)
from sewable.solver.baselines import solve_independent_rules, solve_global_lsq   # B1, B2 (same signature as solve)
from sewable.solver.benchmark import make_edit_benchmark, run_benchmark
from sewable.solver.variables import VarIndex, make_mirrored_panel
from sewable.solver.fixtures import bodice_case, bodice_ease_case, skirt_case, mirror_case, dart_case, tangent_case
from sewable.solver import accepted, displacement_stats, REJECT_REASONS   # D-006 acceptance, E1 displacement
accepted(result) -> bool
displacement_stats(result, original=None) -> {median_mm, p95_mm, max_mm, mean_mm, n}
```

`SolveResult`: `pattern` (solved copy; the input is never modified), `converged`, `iterations`,
`max_residual_mm` (largest hard residual), `residuals` (every solver constraint, including mirrors), `unsolvable`
(constraint ids), `moved_mm` (per panel: largest displacement of any vertex or control point), `log` (setup,
per-iteration records, neighbourhood rings, diagnosis, done), `reason`
(`converged | moved_too_much | unsolvable | degenerate | max_iter | stalled | diverged | no_free_variables`),
`max_soft_residual_mm`, `runtime_s`, `version`, `graph` (the edited graph, set by `apply_edit`), `diagnostics`,
`exceeded_move_budget` (largest point move > `max_move_mm`, set in both budget modes; also in `summary()` and the
`done` log record).

`SolverConfig` (defaults): `tol_mm = RESIDUAL_TOL_MM = 0.1`, `polish_tol_mm = 1e-4`, `max_iter = 100`,
`panel_weights = {}` (larger = moves less), `freeze = []` (panel names or `(panel, vertex)`),
`max_step_mm = 2` (step cap per point per iteration), `max_move_mm = 5` (total displacement budget),
`move_budget = 'fail'` (`'fail' | 'report'`, see below), `abort_move_mm = 100` (divergence guard), `local_first = True`, `eliminate_mirror = True`, `soft_compliance = 1`,
`tangent_ref_mm = 100`, `min_edge_mm = 1`, `diagnose = True`, `diagnose_max_constraints = 40`.

## Variables

Slots are every panel vertex and every interior Bézier control point (`edge.pts[1:-1]`). Lines have no interior
points, so they stay lines; arcs have none either and keep their `radius`, so their length depends on the chord
only. The full state is `X ∈ R^{2·slots}`; the solver works on free variables `x` with an affine map

    X_s = B_s x[cols_s] + c_s

* free slot: two columns, `B = I`; frozen slot: no columns, `c = current position`;
* mirror `mirror(a, b, axis = {point p0, dir d})`: the reflection `X_b = R X_a + t`, `R = 2 d dᵀ − I`,
  `t = (I − R) p0`, maps panel_a's **local** coordinates to panel_b's local coordinates (both panels keep their own
  upright 2D frame; the axis is given in panel_a's frame). panel_b's slots are eliminated: `B_b = R B_a`,
  `c_b = R c_a + t`. Reflection reverses orientation, so edge i of the CCW panel_b is the reversed reflection of
  edge `(s − i) mod n` of panel_a; the shift s is chosen by geometry (least squares over points, edge kinds must
  match) or fixed by an optional `args['vertex_map']` (b vertex → a vertex). `make_mirrored_panel` builds a
  panel_b in this convention;
* self-mirror (`panel_a == panel_b`, a symmetric panel): paired points are eliminated, points mapped onto
  themselves get one column on the axis, `X = p0 + u d`;
* chains (b mirrors a, c mirrors b) compose; a panel that is panel_b of two mirrors, or a master that is later
  declared panel_b, keeps the second mirror as explicit linear rows (`X_b − R X_a − t = 0`); topology mismatches
  are reported as unsolvable instead of crashing;
* freezing an eliminated point freezes its master.

The initial free vector is the W-weighted projection `x = (PᵀWP)⁻¹ PᵀW (X − c)`: for a consistent input it reads
the masters; for an inconsistent mirror pair it averages panel_a and the reflected panel_b by panel weight (the
closest mirror-consistent state). `PᵀWP` is diagonal because reflections are orthogonal, so the free weights are
`w_j = Σ_s w_panel(s) ‖B_s[:, j]‖²`: an eliminated panel adds its weight to its master.

## Residual rows and Jacobians (`constraints.py`)

All lengths are sew-line arc lengths by 24-point Gauss–Legendre quadrature with the analytic gradients of
`sewable.core.geometry` (`length_grad`). Rows carry slot gradients; the chain rule to `x` is `∂r/∂x = Σ_s ∂r/∂X_s B_s`.

| type | rows | residual |
|---|---|---|
| `seam_equal(a, b)` | 1 eq | `L(a) − L(b)` |
| `gather(a, b, r)` | 1 eq | `L(a) − r L(b)` |
| `ease(a, b, r_max)` | 2 ineq | `lo: L(b) − L(a) ≤ 0`, `hi: L(a) − (1 + r_max) L(b) ≤ 0`; a row is active only while violated (> 0) |
| `dart(leg1, leg2, apex)` | 1 eq (+2 per leg) | `L(leg1) − L(leg2)`; when a leg on the apex panel does not use the apex vertex index, its nearest end must coincide with the apex (x, y rows) |
| `dimension(q, value)` | 1 eq or soft | `q(X) − value`; kinds `edge_length`, `seam_length` (sum over refs), `vertex_distance`, `panel_width` / `panel_height` (`[panel]`: vertex extent via argmax/argmin; `[panel, i, j]`: `|X_j − X_i|` along the axis) |
| `tangent(panel, v)` | 1 eq | `ℓ · atan2(t_in × t_out, t_in · t_out)` with `t_in = e_in'(1)`, `t_out = e_out'(0)`, `ℓ = tangent_ref_mm`; 0.1 mm ⇔ 0.057° |
| `mirror` (not eliminated) | 2 per point pair | `X_b − R X_a − t` |

Tangent gradients: `∂θ/∂t_in = (d ∂c/∂t_in − c t_out)/(c² + d²)` (c = cross, d = dot), times `∂t/∂P_k` = `B'_k(t) I`
for Béziers, `∓I` for lines, central differences for arcs. Reported residuals are signed: ease reports the
violation (negative = the declared long side is too short), mirror the largest point deviation, tangent `ℓ·θ`.
Every row is checked against central finite differences in `tests/test_solver_core.py::JacobianTest`.

## Step and iteration (`engine.py`)

    dx = −W⁻¹ Jᵀ (J W⁻¹ Jᵀ + A + μ s I)⁻¹ g

`J` = Jacobian of the active rows w.r.t. the moving columns, `W` = diagonal free weights, `A` = compliance
(0 for hard rows, `soft_compliance / weight` for soft dimensions), `s` = mean diagonal of `J W⁻¹ Jᵀ` (scale-free
damping). Levenberg control with a two-criterion filter: a step is accepted when the merit
`Σ_hard g² + Σ_ineq max(0, g)² + 10⁻⁶ Σ_soft w g²/α` decreases, **or** when the soft energy `Σ_soft w g²` decreases
while the largest hard violation stays below `max(previous, hard_slack_frac · tol_mm)` (0.05 mm by default; the
second-order hard error of a capped soft-driven step, removed again by the next step). Accepted: μ ← 0.3 μ;
rejected: μ ← 10 μ, until `mu_max`, then `stalled`. Each step is scaled so no point moves more than
`max_step_mm`. Iteration stops when every hard row is below `polish_tol_mm` **and** the soft rows are met
(< `polish_tol_mm`) or no longer improving (largest soft residual decreased by < `polish_tol_mm` over the last
step, or step < `step_tol_mm`), at `max_iter`, or when a point has moved more than `abort_move_mm` (`diverged`).
So a 15 mm soft change under a 2 mm step cap takes ≥ 8 steps and is met, while a soft row that conflicts with
hard rows stops at its least-squares compromise; `max_soft_residual_mm` reports what is left either way.
`converged` means max hard residual < `tol_mm`; a converged solve whose largest point displacement exceeds
`max_move_mm` is returned with `converged=False, reason='moved_too_much'` (the pattern is still returned).
Relations met only by collapsing an edge below `min_edge_mm` (e.g. `seam_equal` + `gather` on one pair of short
edges) are a failure (`degenerate`), not a solution.

**Move budget (D-006).** `max_move_mm` is a failure criterion only with `move_budget='fail'` (default: GT patterns,
E2/E3 editing). With `move_budget='report'` (generated patterns) a converged solve over `max_move_mm` stays
`converged=True, reason='converged'` and is only flagged `exceeded_move_budget`; `abort_move_mm` remains the
divergence guard in both modes (the iteration stops at that total move, and a report-mode solve that converged
beyond it is returned as `converged=False, reason='diverged'`). The solved geometry is identical in both modes
(the local rings still prefer solutions within `max_move_mm`); only the verdict differs. B1/B2 honour the switch.
`accepted(result)` = `converged` and `reason ∉ REJECT_REASONS = {degenerate, unsolvable, diverged, max_iter,
stalled, no_free_variables}` (a `moved_too_much` result is not converged, so not accepted either).
`displacement_stats(result)` gives median / p95 / max / mean of `moved_mm` over panels, or with
`original=<solver input>` over every vertex and control point, for the E1 fidelity axis. Measured
(`tests/test_solver_accept.py`, `perturb_pattern` σ = 0.5…20 mm, 6 seeds, four synthetic garments): GT
displacement 0 and accepted; under `'report'` acceptance 100 % at every σ while the per-slot p95 rises
≈ 0.3 → 35 mm; under `'fail'` acceptance falls to ≈ 0 by σ = 10–20 mm.

Fixed points: with consistent constraints every row goes to zero (quadratic convergence of Gauss–Newton). With
soft rows that conflict with hard ones the fixed points are weighted least-squares stationary points with weight
≈ 1/μ for hard and 1/A for soft rows, so soft dimensions give way (hard rows stay ≈ 1e-5 mm). Harvest emits its
dimension constraints as soft.

**Idempotence.** `solve` returns immediately (0 iterations, unchanged copy) when no hard row is ≥ `tol_mm` and no
soft row is ≥ `tol_mm`; a solved pattern satisfies that. With conflicting soft rows the second solve starts at a
stationary point and the first step is rejected (`stalled`), so nothing moves. Tested to 1e-6 mm.

## Dependency neighbourhood (`neighbourhood.py`)

Bipartite graph constraints ↔ free columns (structural dependencies after elimination/freezing). Violated
constraints are grouped by connected component. For each group, ring 0 moves only the variables of the violated
constraints and enforces every constraint touching them (so satisfied relations outside cannot break); ring k+1
adds the variables of every constraint of ring k. A ring is accepted when its hard rows converge, its soft rows
are met and no point moved beyond `max_move_mm`; otherwise the state is restored and the ring grows, up to the
whole component (accepted as is). A global pass follows only if something is still violated. Effect: a shoulder
seam error never touches the sleeve (global min-norm moves it by 0.04 mm), at the price that the local solution is
not the global minimum-norm one (e.g. 1.39 mm vs 1.23 mm largest move in one eased-armhole case).
`local_first=False` gives the plain global projection.

## Unsolvable sets (`solve.find_unsolvable`)

After a failure (`max_iter`, `stalled`, `diverged` while hard rows are unmet, `degenerate`): candidate set = failing constraints + every
constraint sharing a variable with them (whole component if that ring alone is solvable). A deletion filter tries
to drop candidates in order of increasing |residual| at the failed state; a constraint is dropped when the rest
stays unsolvable (trial = global solve of the subset, no move budget, must converge without diverging or
collapsing edges). The result is irreducible: removing any member makes the rest solvable. `diagnostics` also
holds the numerical rank of the candidate rows and the inconsistency `‖(I − J J⁺) g‖` at the start state (a rank
drop with nonzero inconsistency is a linearised contradiction, e.g. `seam_equal` + `gather` + a band dimension on
the same pair: 3 rows, rank 2, 117 mm). The returned pattern is the solve of the graph **without** the unsolvable
subset, so every other relation still holds; `converged=False`, `reason='unsolvable'`. Topology errors of mirrors
are reported directly. Cost: one trial per candidate (0.1–0.25 s on the synthetic garments).

## Edits (`edit.py`)

`apply_edit(pattern, graph, edit)` copies pattern and graph, applies the edit, re-solves with move budget
`max_move_mm + |requested change|` (so an intended 30 mm change is not `moved_too_much`), and returns the
`SolveResult` with `result.graph` = edited graph and `diagnostics['edit']`.

* `{"kind": "dimension", "quantity", "value"}` sets every dimension on the quantity (an `expr` moves to
  `meta['overridden_expr']`) or adds a hard one (`configured`); optional `define = {kind, refs}` declares a missing
  quantity, optional `soft`.
* `{"kind": "constraint", "id", "args"}` merges args (e.g. gather `r`) and re-validates.
* `{"kind": "vertex", "panel", "index", "xy"}` moves and pins the vertex; a vertex of an eliminated mirror panel is
  moved through its master (`X_a = Rᵀ(xy − t)` pinned).
* `{"kind": "body", "measurements", "design"?}` re-evaluates every `expr` with `safe_eval`: `ast`-based, numbers,
  `+ − * / ** %`, unary minus, `min max abs sqrt round`; names flat (`0.5*bust + 20`, from
  `graph.meta['measurements']`) or dotted as harvest writes them (`10 * ((body.waist / 2) + design.waistband.ease)`,
  resolved through `pattern.meta['body']` / `pattern.meta['design']` by dict lookup only). Everything else
  (attribute access on objects, subscripts, other calls, lambdas, conditionals, huge exponents) raises `ExprError`.

## Baselines and benchmark

* **B1** `solve_independent_rules`: closed-form single-constraint rules in graph order (seams: Korosteleva-style
  mean-length clamp by scaling each edge about one endpoint; gather/ease: proportional clamp; dart: mean leg
  length about the apex; tangent: rotate the outgoing handle; mirror: copy the reflection), up to 50 sweeps.
* **B2** `solve_global_lsq`: `scipy.optimize.least_squares` (trf, analytic Jacobian) over all free variables,
  hard rows ×1000, soft rows ×√w, Tikhonov 1e-2, mirrors as rows, no neighbourhood.

Documented cases (tests in `tests/test_solver_baselines.py`):
* B1 worse — `tangent_case(4°)`: B1 rotates one handle, 5.09 mm move (`moved_too_much`); GN 1.88 mm.
* B2 slower — `bodice_ease_case`, armhole +8 mm (stitch 2, side a): GN 2 iterations ≈ 6 ms; B2 84 function
  evaluations ≈ 110 ms (the `max(0, g)` ease penalty is only piecewise smooth).
* 50-edit benchmark (bodice, eased bodice, gathered skirt, mirrored bodice; seed 0, 10 edits per family):

| solver | success | mean change | mean of max change | mean / max runtime | own `converged` flag |
|---|---|---|---|---|---|
| GN (local first) | 50/50 | 1.46 mm | 6.79 mm | 6.9 / 20 ms | 50/50 |
| B1 | 50/50 | 1.59 mm | 12.58 mm | 10.0 / 40 ms | 48/50 |
| B2 | 50/50 | 1.48 mm | 6.58 mm | 21.3 / 240 ms | 50/50 |

Success is checked independently with `residuals()` on the edited graph (all hard relations < 0.1 mm, pinned
vertex exactly in place). The synthetic set is small and easy; the separation should be re-measured on harvested
GCD patterns.

## Measured behaviour (synthetic garments, this machine)

Injected seam errors of ±2…10 mm on every stitch and both sides, `max_move_mm = 20` (re-measured with the
sewable-by-construction `bodice_with_sleeves`):

| case | solves | median | p95 | max | iterations (median / max) |
|---|---|---|---|---|---|
| bodice + sleeve (8 constraints) | 100 | 3.9 ms | 6.2 ms | 6.9 ms | 2 / 3 |
| eased bodice (5) | 100 | 3.2 ms | 4.8 ms | 6.7 ms | 2 / 3 |
| gathered skirt (2) | 20 | 0.7 ms | 0.8 ms | 0.8 ms | 2 / 3 |
| mirrored bodice (6) | 100 | 4.4 ms | 5.7 ms | 6.5 ms | 2 / 4 |

All reach < 1e-4 mm. With the default 5 mm budget, a few 8–10 mm errors on the mirrored front are
`moved_too_much` (the closest solution needs 5.03 mm; B2 finds the same). Scaling with N stacked bodices, one
error each: 230 / 460 / 920 free variables → 26 / 88 / 215 ms local-first, 20 / 48 / 99 ms global.

## Limitations

* Local-first is not globally minimum-norm (see above), and its cost grows with the number of violated groups
  because every pass writes and reads the full state (Python loops per slot).
* `panel_width/height` with `[panel]` refs use vertex extents only (curve bulges ignored) and are not
  differentiable at ties; use `[panel, i, j]` refs where possible.
* Tangent: the residual is an angle, the cusp θ = π is a singular point; arc tangent Jacobians use finite differences.
* Arcs keep their radius: a minor arc cannot exceed πR, so a length edit beyond that is unsolvable by design.
* No geometric validity guard beyond degenerate edges: self-intersections, spikes and flipped panels are SewCheck's job.
* Mirror elimination is one master per panel and order-dependent for chains declared out of order (the fallback
  rows still enforce them); `moved_mm` includes the averaging of an inconsistent mirror pair.
* The diagnosis is a deletion filter: O(candidates) trial solves, capped at `diagnose_max_constraints`; it isolates
  one irreducible subset, not all of them.
* B1/B2 are reimplementations for E3, not the original authors' code.

## What to profile on real GCD data

1. Problem size per garment: free variables, rows, share of curves/arcs; time split between row evaluation (GL
   quadrature per edge per row), Jacobian assembly, the m×m solve and the per-slot write-back.
2. Neighbourhood statistics: ring at which groups are accepted, how often a group grows to its component, and
   local-vs-global displacement and runtime.
3. Mirror: correspondence success rate and rms on harvested `mirror` constraints (with/without `vertex_map`).
4. Budget: distribution of the largest point move on harvested patterns (should be ≈ 0) and on generator outputs;
   rate of `moved_too_much` at 5 mm, and how it varies with `max_step_mm`.
5. Soft dimensions (harvest emits them soft): how often they conflict with seams and by how much.
6. Diagnosis cost and the size of unsolvable subsets on generator outputs (the process-feasibility signal).
7. Iterations / `stalled` events with many ease inequalities (active-set chattering).
