# Interfaces (frozen for the parallel build; change requests in docs/CORE_CHANGE_REQUESTS.md)

All functions take and return `sewable.core` objects. Signatures below are the contract between packages.
Implementations may add keyword arguments with defaults, never remove or rename these.

## core (given)
```python
from sewable.core import Pattern, Panel, Stitch, Edge, Line, QuadBezier, CubicBezier, Arc
from sewable.core import ConstraintGraph, Constraint, Quantity, seam_relations_from_stitches
from sewable.core import load_garmentcode            # GarmentCode / GCD spec JSON -> Pattern (mm, CCW)
from sewable.core.synth import bodice_with_sleeves, gathered_skirt, inject_seam_error, inject_spike, inject_micro_segment
Pattern.load(path) / .save(path) / .to_json() / .from_json(d) / .copy()
ConstraintGraph.load / .save / .to_json / .from_json / .add(c) / .by_type(...) / .validate_against(pattern) / .summary()
```
Variables of a pattern for the solver: all `Panel.vertices` rows and all interior control points of Bézier edges
(`edge.pts[1:-1]`). Arcs carry a fixed radius. `Panel.sync_edges()` copies vertex positions into edge endpoints.

## harvest (agent H)
```python
from sewable.harvest import HARVEST_VERSION
from sewable.harvest.hooks import install_hooks, uninstall_hooks, HarvestRecorder
    # install_hooks(recorder) monkeypatches pygarment: Interface stitching (-> seam_equal | gather with ruffle factor),
    # mirror copy (-> mirror), dart helper (-> dart), projection (-> seam_equal | ease), body-formula parameters (-> dimension)
from sewable.harvest.reinstantiate import harvest_design(design_params: dict, body: dict, *, pygarment=None) -> tuple[Pattern, ConstraintGraph]
from sewable.harvest.consistency import check_consistency(pattern, graph, tol_mm=0.5) -> dict   # residual per constraint, pass flag
from sewable.harvest.dataset import build_shards(spec_dir, out_dir, split_cfg) -> dict          # JSONL shards + splits.json
from sewable.harvest.stub import FakePygarment                                                  # test double exposing the hooked API
```
Tests run against `FakePygarment` (no real pygarment here). The hook layer must expose a single place where the
real pygarment class/function names are configured (`hooks.TARGETS`) so the user can fix names against their installed version.

## solver (agent S)
```python
from sewable.solver import SOLVER_VERSION, SolverConfig, SolveResult, solve, residuals, jacobian
solve(pattern: Pattern, graph: ConstraintGraph, cfg: SolverConfig | None = None) -> SolveResult
    # SolveResult: pattern (solved copy), converged: bool, iterations: int, max_residual_mm: float,
    #              residuals: dict[constraint_id, float], unsolvable: list[constraint_id], moved_mm: dict[panel, float],
    #              log: list[dict]
residuals(pattern, graph) -> dict[constraint_id, float]          # signed residual per constraint (mm or ratio*len)
jacobian(pattern, graph) -> (J: np.ndarray, var_index: VarIndex)  # analytic, dense is fine (< 5k variables)
from sewable.solver.edit import apply_edit(pattern, graph, edit: dict) -> SolveResult
    # edit kinds: {"kind": "dimension", "quantity": name, "value": mm} | {"kind": "constraint", "id": cid, "args": {...}}
    #             | {"kind": "vertex", "panel": p, "index": i, "xy": [x, y]} | {"kind": "body", "measurements": {...}}
from sewable.solver.baselines import solve_independent_rules(...)  # B1
from sewable.solver.baselines import solve_global_lsq(...)         # B2 (scipy least_squares on all constraints, no neighbourhood)
from sewable.solver.benchmark import make_edit_benchmark(patterns, n=50, seed=0) -> list[dict]
```
Rules: damped Gauss–Newton minimum-norm step `dx = -W^-1 J^T (J W^-1 J^T + mu I)^-1 g` applied until all hard
residuals < `RESIDUAL_TOL_MM`; mirrored panels eliminated (panel_b expressed through panel_a); dependency
neighbourhood solved first; edge types preserved (lines stay lines, arcs keep radius); per-panel weights from
`SolverConfig.panel_weights`; max single-vertex displacement `SolverConfig.max_move_mm` (default 5) else report; idempotent.

## check (agent C)
```python
from sewable.check import CheckConfig, Report, Item, check_pattern
check_pattern(pattern: Pattern, graph: ConstraintGraph | None = None, cfg: CheckConfig | None = None,
              compiled: CompiledPattern | None = None, dxf_path: str | None = None) -> Report
    # T0 structure, T1 cut geometry, T2 seams by declared intent (from graph; falls back to stitch.type), T2g grain,
    # T3 export (needs compiled/dxf), T4 marker (needs compile.nesting), T5 simulation (hook: external results dict)
Report.spr() -> bool ; Report.passed(level) ; Report.to_json() ; Report.summary()
from sewable.check.audit import reparse_dxf(path) -> dict ; compare_roundtrip(pattern, compiled, reparsed, tol_mm=0.5) -> list[Item]
```

## compile (agent C)
```python
from sewable.compile import COMPILE_VERSION, CompileProfile, CompiledPattern, compile_pattern, write_dxf, read_dxf, roundtrip
compile_pattern(pattern: Pattern, graph: ConstraintGraph, profile: CompileProfile | None = None) -> CompiledPattern
    # CompiledPattern.pieces[name]: sewline polyline, cutline polyline (allowance + corner rules), notches [(xy, kind, depth, width, angle)],
    #   grain line, fold line, piece text; every field has .provenance
write_dxf(compiled: CompiledPattern, path) ; read_dxf(path) -> dict ; roundtrip(pattern, graph, path, tol_mm=0.5) -> list[Item]
from sewable.compile.nesting import nest_strip(compiled, fabric_width_mm, allow_rotations=(0, 180)) -> dict  # utilisation diagnostic
```
Allowance defaults by edge role: neckline 6, seam and armhole 10, shoulder and side 13, hem 25–40 mm (profile).
Notch pairs are derived from seam relations at corresponding arc-length fractions (equal for `seam_equal`,
proportional for `ease`/`gather`), first notch ~25 cm from the seam start, spacing <= 60 cm, never symmetric.

## gen (agent G)
```python
from sewable.gen.schema import CONSTRAINT_TOKENS, pattern_to_text(pattern, graph, compact_mirror=False) -> str
from sewable.gen.schema import text_to_pattern(text) -> tuple[Pattern, ConstraintGraph, list[str]]   # problems list
from sewable.gen.schema import json_schema() -> dict ; grammar_ebnf() -> str                         # for XGrammar / outlines
from sewable.gen.data import build_sft_jsonl(shards_dir, renders_dir, captions_jsonl, out_path, cfg) -> dict
from sewable.gen.train import main(cfg_path)      # transformers + peft LoRA on Qwen3-VL-8B/4B, import-guarded
from sewable.gen.infer import generate(image=None, text=None, cfg=...) -> tuple[Pattern, ConstraintGraph, dict]
from sewable.gen.metrics import constraint_pr(pred: ConstraintGraph, gt: ConstraintGraph) -> dict      # per type P/R/F1, solvability flag
```
The text format is PatternGSL-style JSON for panels/edges/stitches followed by a `constraints` list using the
ten types; `text_to_pattern` must never crash on malformed input, it returns problems.

## pipeline (agent P)
```python
from sewable.pipeline.parse import load_any(path) -> Pattern                 # D1: .dxf (ASTM/AAMA layers) or .json (GarmentCode / gslm-lite / PatternGSL)
from sewable.pipeline.mesh import mesh_pattern(pattern, target_edge_mm=10.0) -> GarmentMesh
    # per-panel CDT, boundary sampled at matched arc-length fractions so that every stitch has vertex correspondences
from sewable.pipeline.place import initial_placement(mesh, body: BodyModel, pattern) -> GarmentMesh  # box placement from GCD metadata, else seed-piece heuristic
from sewable.pipeline.xpbd import XPBDConfig, simulate(mesh, body, cfg) -> SimResult   # Warp kernels if available, numpy reference otherwise
    # constraints: stretch, shear (diagonals), dihedral bending, sewing (zero rest length, ramp-in), gravity, SDF body collision + friction, spatial-hash self-collision
    # SimResult: positions over time (subsampled), static_frame, seam_alignment_mm per stitch, penetration counts, strain per panel, runtime
from sewable.pipeline.viewer import write_html_viewer(sim: SimResult, pattern, path)    # self-contained three.js HTML + 2D overlay (matplotlib PNG)
from sewable.pipeline.report import write_report(sim, check_report, path) -> dict       # D5
```
Static criterion: fewer than 1.5 % of vertices move more than 0.3 mm per frame; frame cap 2400; all thresholds in `XPBDConfig`.

## eval (agent E)
```python
from sewable.eval.metrics import panel_iou_cd(pred: Pattern, gt: Pattern) -> dict   # Hungarian matching on panels, 2D IoU, Chamfer (mm)
from sewable.eval.metrics import stitch_f1(pred, gt) -> dict ; chamfer_3d(a, b) -> float
from sewable.eval.baselines import load_aipparel(path), load_sewingldm(path), load_sewformer(path), load_chatgarment(path), load_garmentx(path) -> Pattern
from sewable.eval.protocols import run_e0_spike(cfg), run_e1(cfg), run_e2_editing(cfg), run_e3_solver(cfg), run_e4_reliability(cfg), run_e5_forms(cfg)
from sewable.eval.stats import kappa, pabak, mcnemar, bootstrap_ci, threshold_sweep
from sewable.eval.index import manufacturability_index(report, compiled, nest, sim) -> dict   # layered: format, sewability, solvability, nesting, simulation
```

## Missing-information policy (all packages)
`reject` when a required field is absent and cannot be derived (e.g. no stitches at all), `default` only through a
`CompileProfile` or `SolverConfig` value that is written to the output with provenance `configured`, otherwise
`report unknown`. Never invent intent from geometry.
