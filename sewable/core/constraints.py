"""Constraint graph for constrained-sketch patterns (frozen interface, see docs/INTERFACES.md).

A pattern (sewable.core.pattern.Pattern) is panels + stitches. A ConstraintGraph is a list of typed
relations whose arguments reference panels, edges, vertices and declared quantities of that pattern.
Every constraint and every derived field carries a provenance tag.

Vocabulary (CONVENTIONS.md §8, proposal Table 2). Exactly these ten types exist:
    seam_equal(a, b)                  stitched edges have equal sew-line arc length         solver (hard)
    ease(a, b, r_max)                 len(long) <= (1 + r_max) * len(short), long declared   solver (inequality)
    gather(a, b, r)                   len(long) == r * len(short), r >= 1.10                 solver (hard)
    mirror(panel_a, panel_b, axis[, vertex_map])  panel_b is the reflection of panel_a about `axis`; optional
                                      vertex_map: list of panel_b vertex index per panel_a vertex   solver (linear)
    dart(leg1, leg2, apex)            dart legs equal length, shared apex vertex             solver (hard)
    dimension(quantity, value[, expr]) a measurable quantity equals a value (mm); `expr` keeps the body/design
                                      formula it was derived from (harvest)                 solver (soft|hard)
    tangent(panel, vertex)            adjacent curves meet with a common tangent             solver (hard)
    notch_pair(a, s, b, t)            notches at corresponding arc-length fractions          compile (derived)
    grain(panel, dir)                 grain direction of a panel in its local frame          check (annotation)
    fold(panel, edge)                 edge lies on a fold (half panel)                       check (annotation)

Provenance values: predicted | harvested | derived | configured | unknown.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

PROVENANCE = ("predicted", "harvested", "derived", "configured", "unknown")

SOLVER_TYPES = ("seam_equal", "ease", "gather", "mirror", "dart", "dimension", "tangent")
COMPILE_TYPES = ("notch_pair",)
CHECK_TYPES = ("grain", "fold")
ALL_TYPES = SOLVER_TYPES + COMPILE_TYPES + CHECK_TYPES

# default tolerances (mm or ratio); every consumer must read them from here, not hard-code them
RESIDUAL_TOL_MM = 0.1          # solver convergence: all hard residuals below this
EASE_STRICT = 0.03             # default r_max for ease when none is declared
GATHER_MIN = 0.10              # a gather ratio below 1 + GATHER_MIN is not a gather

EdgeRef = Tuple[str, int]      # (panel name, edge index)
VertexRef = Tuple[str, int]    # (panel name, vertex index)


class ConstraintError(ValueError):
    pass


@dataclass
class Quantity:
    """A named measurable of the pattern used by `dimension` constraints.

    kind: 'edge_length' | 'vertex_distance' | 'panel_width' | 'panel_height' | 'seam_length'
    refs: the panel/edge/vertex references the quantity is measured on (kind-specific)
    """
    name: str
    kind: str
    refs: List[Any]

    def to_json(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "refs": [list(r) if isinstance(r, tuple) else r for r in self.refs]}

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Quantity":
        return Quantity(d["name"], d["kind"], [tuple(r) if isinstance(r, list) and len(r) == 2 and isinstance(r[0], str) else r for r in d["refs"]])


@dataclass
class Constraint:
    type: str                              # one of ALL_TYPES
    args: Dict[str, Any]                   # type-specific, see `validate`
    provenance: str = "unknown"            # one of PROVENANCE
    weight: float = 1.0                    # solver weight (hard constraints ignore it unless `soft`)
    soft: bool = False                     # dimension constraints may be soft
    id: Optional[str] = None               # stable identifier (harvest assigns 'h:<n>', generator 'p:<n>')
    meta: Dict[str, Any] = field(default_factory=dict)

    # ----------------------------------------------------------------------------------------
    def validate(self) -> None:
        if self.type not in ALL_TYPES:
            raise ConstraintError(f"unknown constraint type {self.type}")
        if self.provenance not in PROVENANCE:
            raise ConstraintError(f"unknown provenance {self.provenance}")
        a = self.args
        need = {
            "seam_equal": ("a", "b"),
            "ease": ("a", "b", "r_max"),
            "gather": ("a", "b", "r"),
            "mirror": ("panel_a", "panel_b", "axis"),
            "dart": ("leg1", "leg2", "apex"),
            "dimension": ("quantity", "value"),
            "tangent": ("panel", "vertex"),
            "notch_pair": ("a", "s", "b", "t"),
            "grain": ("panel", "dir"),
            "fold": ("panel", "edge"),
        }[self.type]
        missing = [k for k in need if k not in a]
        if missing:
            raise ConstraintError(f"{self.type}: missing args {missing}")
        if self.type == "gather" and float(a["r"]) < 1.0 + GATHER_MIN:
            raise ConstraintError(f"gather ratio {a['r']} below 1 + {GATHER_MIN}")
        if self.type == "ease" and not (0.0 <= float(a["r_max"]) <= 0.5):
            raise ConstraintError(f"ease r_max {a['r_max']} out of range [0, 0.5]")
        if self.type == "mirror":
            ax = a["axis"]
            if not (isinstance(ax, dict) and "point" in ax and "dir" in ax):
                raise ConstraintError("mirror axis must be {'point': [x, y], 'dir': [dx, dy]} in panel_a's frame")

    def edge_refs(self) -> List[EdgeRef]:
        a = self.args
        if self.type in ("seam_equal", "ease", "gather", "notch_pair"):
            return [tuple(a["a"]), tuple(a["b"])]
        if self.type == "dart":
            return [tuple(a["leg1"]), tuple(a["leg2"])]
        if self.type == "fold":
            return [(a["panel"], int(a["edge"]))]
        return []

    def panel_refs(self) -> List[str]:
        a = self.args
        if self.type == "mirror":
            return [a["panel_a"], a["panel_b"]]
        if self.type in ("tangent", "grain", "fold"):
            return [a["panel"]]
        return sorted({e[0] for e in self.edge_refs()})

    def to_json(self) -> Dict[str, Any]:
        d = {"type": self.type, "args": _jsonable(self.args), "provenance": self.provenance,
             "weight": self.weight, "soft": self.soft, "id": self.id, "meta": json.loads(json.dumps(self.meta, default=str))}
        return d

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Constraint":
        c = Constraint(d["type"], _tupled(d.get("args", {})), d.get("provenance", "unknown"),
                       float(d.get("weight", 1.0)), bool(d.get("soft", False)), d.get("id"), d.get("meta", {}))
        c.validate()
        return c


def _jsonable(x: Any) -> Any:
    if isinstance(x, tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def _tupled(args: Dict[str, Any]) -> Dict[str, Any]:
    """Edge/vertex refs are stored as [panel, index] lists in JSON; turn them back into tuples."""
    out = {}
    for k, v in args.items():
        if k in ("a", "b", "leg1", "leg2", "apex") and isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
            out[k] = (v[0], int(v[1]))
        else:
            out[k] = v
    return out


@dataclass
class ConstraintGraph:
    constraints: List[Constraint] = field(default_factory=list)
    quantities: Dict[str, Quantity] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)   # source, harvest version, generator id, ...

    # ----------------------------------------------------------------------------------------
    def add(self, c: Constraint) -> Constraint:
        c.validate()
        if c.id is None:
            c.id = f"c:{len(self.constraints)}"
        self.constraints.append(c)
        return c

    def by_type(self, *types: str) -> List[Constraint]:
        return [c for c in self.constraints if c.type in types]

    def solver_constraints(self) -> List[Constraint]:
        return self.by_type(*SOLVER_TYPES)

    def for_edge(self, ref: EdgeRef) -> List[Constraint]:
        ref = tuple(ref)
        return [c for c in self.constraints if ref in c.edge_refs()]

    def for_panel(self, panel: str) -> List[Constraint]:
        return [c for c in self.constraints if panel in c.panel_refs()]

    def seam_relation_for_stitch(self, a: EdgeRef, b: EdgeRef) -> Optional[Constraint]:
        """The seam relation (seam_equal | ease | gather) that covers the stitch (a, b), if any."""
        a, b = tuple(a), tuple(b)
        for c in self.by_type("seam_equal", "ease", "gather"):
            x, y = tuple(c.args["a"]), tuple(c.args["b"])
            if {x, y} == {a, b}:
                return c
        return None

    def validate_against(self, pattern) -> List[str]:
        """Structural validation against a Pattern (CONVENTIONS.md §8.3). Returns a list of problems.

        - every referenced panel/edge/vertex exists
        - every stitch carries exactly one seam relation (seam_equal | ease | gather)
        - no edge participates in two seam relations
        """
        problems: List[str] = []
        for c in self.constraints:
            for (pn, ei) in c.edge_refs():
                if pn not in pattern.panels:
                    problems.append(f"{c.id}: unknown panel {pn}")
                elif not (0 <= ei < pattern.panels[pn].n_edges()):
                    problems.append(f"{c.id}: edge index {ei} out of range for {pn}")
            for pn in c.panel_refs():
                if pn not in pattern.panels:
                    problems.append(f"{c.id}: unknown panel {pn}")
            if c.type in ("tangent",):
                pn, vi = c.args["panel"], int(c.args["vertex"])
                if pn in pattern.panels and not (0 <= vi < len(pattern.panels[pn].vertices)):
                    problems.append(f"{c.id}: vertex {vi} out of range for {pn}")
            if c.type == "dart":
                pn, vi = c.args["apex"]
                if pn in pattern.panels and not (0 <= int(vi) < len(pattern.panels[pn].vertices)):
                    problems.append(f"{c.id}: apex vertex {vi} out of range for {pn}")
        seen: Dict[EdgeRef, str] = {}
        for c in self.by_type("seam_equal", "ease", "gather"):
            for e in c.edge_refs():
                if e in seen and seen[e] != c.id:
                    problems.append(f"edge {e} in two seam relations ({seen[e]}, {c.id})")
                seen[e] = c.id
        for k, s in enumerate(pattern.stitches):
            if self.seam_relation_for_stitch(s.a, s.b) is None:
                problems.append(f"stitch {k} {s.a}-{s.b} has no seam relation")
        return problems

    # ----------------------------------------------------------------------------------------
    def to_json(self) -> Dict[str, Any]:
        return {"format": "constraint-graph", "version": 1,
                "constraints": [c.to_json() for c in self.constraints],
                "quantities": {k: q.to_json() for k, q in self.quantities.items()},
                "meta": json.loads(json.dumps(self.meta, default=str))}

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "ConstraintGraph":
        if d.get("format") != "constraint-graph":
            raise ConstraintError("not a constraint-graph document")
        g = ConstraintGraph([Constraint.from_json(c) for c in d.get("constraints", [])],
                            {k: Quantity.from_json(q) for k, q in d.get("quantities", {}).items()},
                            d.get("meta", {}))
        return g

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def load(path: Union[str, Path]) -> "ConstraintGraph":
        return ConstraintGraph.from_json(json.loads(Path(path).read_text()))

    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for c in self.constraints:
            out[c.type] = out.get(c.type, 0) + 1
        return out


# --------------------------------------------------------------------------------------------
# helpers used by harvest / generator / solver alike
# --------------------------------------------------------------------------------------------
def seam_relations_from_stitches(pattern, default_type: str = "seam_equal", provenance: str = "derived",
                                 r_max: float = EASE_STRICT) -> ConstraintGraph:
    """Build the minimal constraint graph implied by a pattern's stitch list.

    Every stitch of type plain/unknown becomes seam_equal, ease -> ease(r_max), gather -> gather(r) where r
    is taken from stitch.meta['ratio'] (required). This is what the backbone uses for published generators'
    outputs ("stitch pairs are taken from their own output and labelled plain seams").
    """
    g = ConstraintGraph(meta={"source": "stitches", "default_type": default_type})
    for k, s in enumerate(pattern.stitches):
        a, b = tuple(s.a), tuple(s.b)
        if s.type == "ease":
            # orientation only (which side is declared long): the intent itself is the declared stitch type
            try:
                if pattern.edge(a).length() < pattern.edge(b).length():
                    a, b = b, a
            except (KeyError, IndexError):
                pass
            c = Constraint("ease", {"a": a, "b": b, "r_max": float(s.meta.get("r_max", r_max))}, provenance)
        elif s.type == "gather":
            if "ratio" not in s.meta:
                raise ConstraintError(f"stitch {k} declared gather without meta['ratio']")
            try:
                if pattern.edge(a).length() < pattern.edge(b).length():
                    a, b = b, a
            except (KeyError, IndexError):
                pass
            c = Constraint("gather", {"a": a, "b": b, "r": float(s.meta["ratio"])}, provenance)
        else:
            c = Constraint(default_type, {"a": a, "b": b}, provenance)
        c.meta["stitch"] = k
        g.add(c)
    return g
