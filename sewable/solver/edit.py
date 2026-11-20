"""Editing operators: change one quantity of the pattern or its constraint graph, then re-solve.

    apply_edit(pattern, graph, edit, cfg=None, solver_fn=None) -> SolveResult   (result.graph = edited graph)

Edit kinds (docs/INTERFACES.md):
    {"kind": "dimension", "quantity": name, "value": mm}
        Sets the value of every dimension constraint on `quantity` (an `expr` is moved to meta['overridden_expr']).
        Without such a constraint a hard one is added (provenance 'configured'). Optional "define":
        {"kind": ..., "refs": [...]} declares the quantity when the graph lacks it; optional "soft": bool.
    {"kind": "constraint", "id": cid, "args": {...}}
        Merges `args` into the constraint (e.g. a new gather ratio) and re-validates it.
    {"kind": "vertex", "panel": p, "index": i, "xy": [x, y]}
        Moves the vertex, pins it (SolverConfig.freeze) and re-solves the rest. A vertex of an eliminated mirror
        panel is moved through its master (the reflection of xy is pinned on the master panel).
    {"kind": "body", "measurements": {...}, "design": {...} (optional)}
        Merges the measurements into graph.meta['measurements'] (and pattern.meta['body'] for harvested patterns)
        and re-evaluates every dimension constraint that carries an `expr` with a small safe evaluator. Names in
        expressions are flat ("0.5*bust + 20") or dotted as written by harvest
        ("10 * ((body.waist / 2) + design.waistband.ease)", body in cm, design from pattern.meta['design']);
        units are whatever the expression encodes (harvest expressions carry their own x10 cm->mm factor).

The move budget of the re-solve is cfg.max_move_mm plus the size of the requested change (mm), so an intended
30 mm edit is not reported as 'moved_too_much'. The input pattern and graph are never modified.
"""
from __future__ import annotations

import ast
import json
import math
import operator
from typing import Any, Callable, Dict, Mapping, Optional

import numpy as np

from ..core.constraints import Constraint, ConstraintError, ConstraintGraph, Quantity
from ..core.pattern import Pattern
from .constraints import quantity_value
from .engine import SolverConfig, SolveResult
from .solve import _evaluate, solve
from .variables import VarIndex

EDIT_KINDS = ("dimension", "constraint", "vertex", "body")

# ------------------------------------------------------------------------------------------------
# safe expression evaluator
# ------------------------------------------------------------------------------------------------
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: Dict[str, Callable] = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "round": round}
_MAX_EXPR_LEN = 4096
_MAX_EXPR_NODES = 1024
_MAX_EXPR_DEPTH = 64


class ExprError(ValueError):
    pass


def _dotted(node, expr: str) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        raise ExprError(f"disallowed attribute access in {expr!r}")
    parts.append(node.id)
    return ".".join(reversed(parts))


def _lookup(dotted: str, names: Mapping[str, Any], expr: str) -> float:
    """'waist' -> names['waist']; 'body.waist' -> names['body.waist'] or names['body']['waist'] (nested dicts).
    Only plain dict lookups are performed, never Python attribute access."""
    if dotted in names and not isinstance(names[dotted], Mapping):
        v = names[dotted]
    else:
        v: Any = names
        for part in dotted.split("."):
            if not isinstance(v, Mapping) or part not in v:
                raise ExprError(f"unknown measurement {dotted!r} in {expr!r}")
            v = v[part]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ExprError(f"{dotted!r} is not a number in {expr!r}")
    return float(v)


def safe_eval(expr: str, names: Mapping[str, Any]) -> float:
    """Evaluate an arithmetic body expression over `names` (numbers, + - * / ** %, unary -, parentheses,
    min/max/abs/sqrt/round). Names may be dotted (`body.waist`, `design.waistband.ease`, the harvest format);
    they are resolved through nested dicts or flat dotted keys. Anything else (calls of other functions,
    dynamic subscripts, comprehensions, lambdas, conditionals, ...) is rejected.
    Constant-string dictionary subscripts rooted at body/design are supported."""
    if not isinstance(expr, str) or len(expr) > _MAX_EXPR_LEN:
        raise ExprError(f"expression must be a string of at most {_MAX_EXPR_LEN} characters")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, RecursionError) as ex:
        raise ExprError(f"syntax error in {expr!r}: {ex}") from None

    pending = [(tree, 1)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > _MAX_EXPR_NODES or depth > _MAX_EXPR_DEPTH:
            raise ExprError("expression exceeds AST size or depth limit")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))

    def dictionary_number(node):
        keys = []
        while isinstance(node, (ast.Subscript, ast.Attribute)):
            if isinstance(node, ast.Subscript):
                if not isinstance(node.slice, ast.Constant) or not isinstance(node.slice.value, str):
                    raise ExprError("only constant-string dictionary keys are supported")
                keys.append(node.slice.value)
            else:
                keys.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in ("body", "design"):
            raise ExprError("dictionary subscripts must be rooted at body or design")
        value = names.get(node.id)
        for key in reversed(keys):
            if not isinstance(value, Mapping) or key not in value:
                raise ExprError(f"unknown dictionary key {key!r}")
            value = value[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ExprError("dictionary expression does not resolve to a number")
        return float(value)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Subscript) or (isinstance(node, ast.Attribute) and any(isinstance(n, ast.Subscript) for n in ast.walk(node))):
            return dictionary_number(node)
        if isinstance(node, (ast.Name, ast.Attribute)):
            return _lookup(_dotted(node, expr), names, expr)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 8:
                raise ExprError("exponent too large")
            return float(_BINOPS[type(node.op)](a, b))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            return float(_UNOPS[type(node.op)](ev(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return float(_FUNCS[node.func.id](*[ev(a) for a in node.args]))
        raise ExprError(f"disallowed syntax {type(node).__name__} in {expr!r}")

    try:
        out = ev(tree)
    except ZeroDivisionError:
        raise ExprError(f"division by zero in {expr!r}") from None
    if not math.isfinite(out):
        raise ExprError(f"non-finite value for {expr!r}")
    return out


# ------------------------------------------------------------------------------------------------
def _deep_update(base: Dict[str, Any], upd: Mapping[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(base, default=str))
    for k, v in (upd or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _design_values(value):
    """Read harvested design leaves without mutating their metadata dictionaries."""
    if isinstance(value, Mapping):
        if "v" in value:
            return _design_values(value["v"])
        return {key: _design_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_design_values(item) for item in value]
    return value


def _copy_graph(graph: ConstraintGraph) -> ConstraintGraph:
    # deep copy: ConstraintGraph.to_json() shares the meta dicts with the source graph
    return ConstraintGraph.from_json(json.loads(json.dumps(graph.to_json(), default=str)))


def _next_id(g: ConstraintGraph, prefix: str = "k") -> str:
    used = {c.id for c in g.constraints}
    n = 0
    while f"{prefix}:{n}" in used:
        n += 1
    return f"{prefix}:{n}"


def prepare_edit(pattern: Pattern, graph: ConstraintGraph, edit: Dict[str, Any], cfg: Optional[SolverConfig] = None):
    """Apply the edit to copies of pattern/graph without solving. Returns (pattern, graph, cfg, info)."""
    cfg = cfg or SolverConfig()
    kind = edit.get("kind")
    if kind not in EDIT_KINDS:
        raise ValueError(f"unknown edit kind {kind!r} (expected one of {EDIT_KINDS})")
    p = pattern.copy()
    for pan in p.panels.values():
        pan.sync_edges()
    g = _copy_graph(graph)
    info: Dict[str, Any] = {"kind": kind}
    delta = 0.0
    freeze = list(cfg.freeze)

    if kind == "dimension":
        name = edit["quantity"]
        if name not in g.quantities and "define" in edit:
            d = edit["define"]
            g.quantities[name] = Quantity.from_json({"name": name, "kind": d["kind"], "refs": d["refs"]})
        if name not in g.quantities:
            raise ConstraintError(f"edit: unknown quantity {name}")
        value = float(edit["value"])
        vidx = VarIndex(p, g, eliminate_mirror=False)
        current, _ = quantity_value(p, vidx, g.quantities[name])
        delta = abs(value - current)
        cs = [c for c in g.by_type("dimension") if c.args["quantity"] == name]
        if cs:
            for c in cs:
                c.args["value"] = value
                if "expr" in c.args:
                    c.meta["overridden_expr"] = c.args.pop("expr")
                if "soft" in edit:
                    c.soft = bool(edit["soft"])
        else:
            c = Constraint("dimension", {"quantity": name, "value": value}, "configured", soft=bool(edit.get("soft", False)))
            c.id = _next_id(g)
            g.add(c)
            cs = [c]
        info.update({"quantity": name, "from": current, "to": value, "constraints": [c.id for c in cs]})

    elif kind == "constraint":
        cid = edit["id"]
        hit = [c for c in g.constraints if c.id == cid]
        if not hit:
            raise ConstraintError(f"edit: unknown constraint id {cid}")
        c = hit[0]
        new_args = dict(c.args)
        for k, v in edit.get("args", {}).items():
            new_args[k] = tuple(v) if k in ("a", "b", "leg1", "leg2", "apex") and isinstance(v, list) else v
        old_args = c.args
        c.args = new_args
        c.validate()
        before = _evaluate(p, g, cfg.tangent_ref_mm)[0].get(cid, 0.0)
        delta = abs(before)
        info.update({"id": cid, "from": {k: old_args.get(k) for k in edit.get("args", {})}, "to": dict(edit.get("args", {}))})

    elif kind == "vertex":
        pn, vi = edit["panel"], int(edit["index"])
        xy = np.asarray(edit["xy"], dtype=float).reshape(2)
        if pn not in p.panels or not (0 <= vi < len(p.panels[pn].vertices)):
            raise ConstraintError(f"edit: unknown vertex ({pn}, {vi})")
        delta = float(np.linalg.norm(xy - p.panels[pn].vertices[vi]))
        vidx = VarIndex(p, g, freeze=(), eliminate_mirror=cfg.eliminate_mirror)
        s = vidx.vertex_slot(pn, vi)
        root, M, t = vidx.root_of(s)
        p.panels[pn].vertices[vi] = xy
        if root != s:   # eliminated mirror vertex: pin its master at the reflected position
            rkey = vidx.slots[root]
            xr = M.T @ (xy - t)
            p.panels[rkey[0]].vertices[rkey[2]] = xr
            freeze.append((rkey[0], rkey[2]))
        freeze.append((pn, vi))
        for pan in p.panels.values():
            pan.sync_edges()
        info.update({"panel": pn, "index": vi, "xy": xy.tolist(), "moved_mm": delta})

    elif kind == "body":
        new_meas = {k: float(v) for k, v in edit.get("measurements", {}).items()}
        meas = dict(g.meta.get("measurements") or p.meta.get("body", {}) or {})
        meas.update(new_meas)
        g.meta["measurements"] = meas
        body = dict(p.meta.get("body", {}) or {})          # harvest: pattern.meta['body'] (cm)
        body.update(new_meas)
        if "body" in p.meta:
            p.meta["body"] = body
        design = _deep_update(dict(p.meta.get("design", {}) or {}), edit.get("design", {}))
        if edit.get("design"):
            p.meta["design"] = design
        names: Dict[str, Any] = dict(meas)
        names["body"] = {**meas, **body}
        names["design"] = _design_values(design)
        changed = {}
        for c in g.by_type("dimension"):
            if "expr" in c.args:
                new = safe_eval(c.args["expr"], names)
                old = float(c.args["value"])
                c.args["value"] = new
                changed[c.id] = (old, new)
                delta = max(delta, abs(new - old))
        info.update({"measurements": dict(edit["measurements"]), "changed": changed})

    budget = cfg.max_move_mm + float(edit.get("budget_factor", 1.0)) * delta
    cfg2 = cfg.replace(freeze=freeze, max_move_mm=budget,
                       abort_move_mm=max(cfg.abort_move_mm, cfg.abort_move_mm + 4.0 * delta))
    info["budget_mm"] = budget
    return p, g, cfg2, info


def apply_edit(pattern: Pattern, graph: ConstraintGraph, edit: Dict[str, Any], cfg: Optional[SolverConfig] = None,
               solver_fn: Optional[Callable[..., SolveResult]] = None) -> SolveResult:
    """Apply an edit and re-solve. `solver_fn(pattern, graph, cfg)` defaults to `solve` (baselines plug in here)."""
    p, g, cfg2, info = prepare_edit(pattern, graph, edit, cfg)
    res = (solver_fn or solve)(p, g, cfg2)
    res.graph = g
    res.diagnostics = dict(res.diagnostics)
    res.diagnostics["edit"] = info
    res.log.append({"event": "edit", **{k: v for k, v in info.items() if k != "changed"}})
    return res
