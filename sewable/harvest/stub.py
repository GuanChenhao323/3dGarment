"""FakePygarment: a small test double exposing the pygarment API surface that `hooks.TARGETS` patches.

It is NOT a re-implementation of pygarment. It reproduces just enough of the object model to exercise the
hook layer offline, under the SAME attribute paths as the real package:

    garmentcode.base.BaseComponent            garmentcode.panel.Panel (.mirror, in place, x -> -x)
    garmentcode.component.Component           garmentcode.interface.Interface (ruffle as [{'coeff','sec'}])
    garmentcode.connector.StitchingRule/Stitches (fraction-based edge-count matching in __init__)
    garmentcode.edge_factory.EdgeSeqFactory.from_verts / .dart_shape   garmentcode.edge.Edge / CurveEdge
    garmentcode.operators.cut_into_edge / cut_corner (projection; accepts an `ease` keyword)
    garmentcode.params.BodyParametrizationBase (.__getitem__)
    assets.garment_programs.meta_garment.MetaGarment ; assets.bodies.body_params.BodyParameters

Three synthetic garment programs (units: cm, like GarmentCode) are built through that surface:
    shirt           left/right halves (left mirrored in place), bust dart in the front side seam,
                    sleeve caps projected onto the armholes with declared ease, CF/CB seams, sleeves
    gathered_skirt  front/back skirt gathered (ruffle) onto waistband pieces
    dart_skirt      four quarter panels with waist darts (left half mirrored), one waistband whose bottom
                    edge is split by the stitching rule into 8 pieces

`write_fake_gcd(root, ...)` writes a GarmentCodeData-v2-style folder tree of such garments
(`<id>_specification.json`, `<id>_design_params.yaml`, `<id>_body_measurements.yaml`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.geometry import QuadBezier, rot90

STUB_VERSION = "stub-1"


# ---------------------------------------------------------------------------------------------
# edges
# ---------------------------------------------------------------------------------------------
class Edge:
    """Straight edge; start/end in program units (cm)."""

    def __init__(self, start, end):
        self.start = np.array([float(start[0]), float(start[1])])
        self.end = np.array([float(end[0]), float(end[1])])

    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    def reflect_x(self) -> None:
        self.start[0] *= -1.0
        self.end[0] *= -1.0

    def curvature(self):
        return None


class CurveEdge(Edge):
    """Quadratic Bézier with one control point in relative coordinates (K&L-2021 / pygarment)."""

    def __init__(self, start, end, control_points):
        super().__init__(start, end)
        self.control_points = [[float(c[0]), float(c[1])] for c in control_points]

    def _abs_ctrl(self):
        d = self.end - self.start
        cx, cy = self.control_points[0]
        return self.start + cx * d + cy * rot90(d)

    def length(self) -> float:
        return QuadBezier(self.start, self._abs_ctrl(), self.end).length()

    def reflect_x(self) -> None:
        super().reflect_x()
        self.control_points = [[c[0], -c[1]] for c in self.control_points]   # reflection flips rot90

    def curvature(self):
        return {"type": "quadratic", "params": [list(self.control_points[0])]}


class EdgeSequence:
    def __init__(self, *edges):
        self.edges: List[Edge] = []
        for e in edges:
            if isinstance(e, EdgeSequence):
                self.edges.extend(e.edges)
            elif isinstance(e, (list, tuple)):
                self.edges.extend(e)
            else:
                self.edges.append(e)

    def __iter__(self):
        return iter(self.edges)

    def __len__(self):
        return len(self.edges)

    def __getitem__(self, i):
        return self.edges[i]

    def index(self, edge) -> int:
        for i, e in enumerate(self.edges):
            if e is edge:
                return i
        raise ValueError("edge not in sequence")

    def substitute(self, old, new) -> "EdgeSequence":
        i = self.index(old)
        self.edges[i:i + 1] = list(new) if isinstance(new, (EdgeSequence, list, tuple)) else [new]
        return self

    def length(self) -> float:
        return float(sum(e.length() for e in self.edges))


class EdgeSeqFactory:
    @staticmethod
    def from_verts(*verts, loop=False):
        pts = [(v[0], v[1]) for v in verts]
        n = len(pts)
        m = n if loop else n - 1
        return EdgeSequence(*[Edge(pts[i], pts[(i + 1) % n]) for i in range(m)])

    @staticmethod
    def dart_shape(width, side_len=None, depth=None):
        if depth is None:
            depth = math.sqrt(float(side_len) ** 2 - (float(width) / 2.0) ** 2)
        a, apex, b = (0.0, 0.0), (float(width) / 2.0, -float(depth)), (float(width), 0.0)
        return EdgeSequence(Edge(a, apex), Edge(apex, b))


# ---------------------------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------------------------
def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n


def cut_into_edge(target_shape, base_edge, offset=0.0, right=True, flip_target=False, tol=1e-2):
    """Insert `target_shape` (local frame: base along +x, shape towards -y) into the straight `base_edge`
    with its centre at distance `offset` from the edge start. Stub convention: the shape points to the
    LEFT of travel (inside a CCW loop). Returns (new_edges, placed_shape_edges, interface_edges)."""
    S, E = base_edge.start, base_edge.end
    u = _unit(E - S)
    n = rot90(u)
    pts = [target_shape[0].start] + [e.end for e in target_shape]
    w = float(pts[-1][0] - pts[0][0])
    c0 = float(offset) - w / 2.0
    world = [S + (c0 + float(p[0])) * u - float(p[1]) * n for p in pts]
    placed = EdgeSequence(*[Edge(world[k], world[k + 1]) for k in range(len(world) - 1)])
    part1, part2 = Edge(S, world[0]), Edge(world[-1], E)
    return EdgeSequence(part1, placed, part2), placed, EdgeSequence(part1, part2)


def cut_corner(target_shape, target_interface, verbose=False, ease=0.0):
    """Stub projection: replace the (single, straight) interface edge by a quadratic curve bulging into the
    panel whose arc length is len(target_shape) / (1 + ease). Returns (new_edges, target_shape, new_interface)."""
    old = target_interface.edges[0]
    panel = target_interface.panel[0]
    target_len = float(EdgeSequence(target_shape).length()) / (1.0 + float(ease))
    chord = old.length()
    if target_len < chord - 1e-9:
        raise ValueError(f"cut_corner: target length {target_len:.3f} shorter than chord {chord:.3f}")
    lo, hi = 0.0, 2.0
    for _ in range(80):
        h = 0.5 * (lo + hi)
        if CurveEdge(old.start, old.end, [[0.5, h]]).length() < target_len:
            lo = h
        else:
            hi = h
    curve = CurveEdge(old.start.copy(), old.end.copy(), [[0.5, 0.5 * (lo + hi)]])
    new_edges = EdgeSequence(curve)
    return new_edges, target_shape, Interface(panel, new_edges)


# ---------------------------------------------------------------------------------------------
# components
# ---------------------------------------------------------------------------------------------
class BaseComponent:
    def __init__(self, name):
        self.name = name
        self.interfaces: Dict[str, Any] = {}
        self.stitching_rules = Stitches()


class Interface:
    def __init__(self, panel, edges, ruffle=1.0):
        if isinstance(edges, Edge):
            edges = EdgeSequence(edges)
        elif not isinstance(edges, EdgeSequence):
            edges = EdgeSequence(*edges)
        self.edges = edges
        self.panel = [panel] * len(edges)
        self.ruffle = [dict(coeff=ruffle, sec=[0, len(edges)])]

    @staticmethod
    def from_multiple(*ints):
        out = Interface.__new__(Interface)
        edges, panels, ruffle, off = [], [], [], 0
        for it in ints:
            edges.extend(it.edges)
            panels.extend(it.panel)
            for s in it.ruffle:
                ruffle.append(dict(coeff=s["coeff"], sec=[s["sec"][0] + off, s["sec"][1] + off]))
            off += len(it.edges)
        out.edges, out.panel, out.ruffle = EdgeSequence(*edges), panels, ruffle
        return out

    def ruffle_list(self) -> List[float]:
        out = [1.0] * len(self.edges)
        for s in self.ruffle:
            for k in range(*s["sec"]):
                out[k] = s["coeff"]
        return out


class StitchingRule:
    def __init__(self, int1, int2, verbose=False):
        self.int1, self.int2 = int1, int2
        n1, n2 = len(int1.edges), len(int2.edges)
        if n1 != n2:
            if n1 == 1:
                self._split(self.int1, self.int2)
            elif n2 == 1:
                self._split(self.int2, self.int1)
            else:
                raise NotImplementedError("stub StitchingRule only splits single-edge interfaces")

    @staticmethod
    def _split(short, long_):
        """Split the single (straight) edge of `short` at the fractions of `long_`'s ruffle-corrected length."""
        e = short.edges[0]
        if isinstance(e, CurveEdge):
            raise NotImplementedError("stub only splits straight edges")
        eff = [x.length() / float(r) for x, r in zip(long_.edges, long_.ruffle_list())]
        tot = sum(eff)
        cuts = np.cumsum(eff)[:-1] / tot
        pts = [e.start] + [e.start + t * (e.end - e.start) for t in cuts] + [e.end]
        new = EdgeSequence(*[Edge(pts[k], pts[k + 1]) for k in range(len(pts) - 1)])
        panel = short.panel[0]
        panel.edges.substitute(e, new)
        coeff = short.ruffle_list()[0]
        short.edges, short.panel = new, [panel] * len(new)
        short.ruffle = [dict(coeff=coeff, sec=[0, len(new)])]

    def assembly(self):
        out = []
        for k in range(len(self.int1.edges)):
            p1, p2 = self.int1.panel[k], self.int2.panel[k]
            out.append([{"panel": p1.name, "edge": p1.edges.index(self.int1.edges[k])},
                        {"panel": p2.name, "edge": p2.edges.index(self.int2.edges[k])}])
        return out


class Stitches:
    def __init__(self, *pairs):
        self.rules = [StitchingRule(*p) for p in pairs]

    def append(self, pair):
        self.rules.append(StitchingRule(*pair))

    def assembly(self):
        out = []
        for r in self.rules:
            out.extend(r.assembly())
        return out


class Panel(BaseComponent):
    def __init__(self, name, label=""):
        super().__init__(name)
        self.label = label
        self.edges = EdgeSequence()
        self.translation = np.zeros(3)
        self.rotation = np.zeros(3)

    def mirror(self, axis=(0, 1)):
        if abs(float(axis[0])) > 1e-9:
            raise NotImplementedError("stub mirrors about the local Y axis only")
        for e in self.edges:
            e.reflect_x()
        self.translation[0] *= -1.0
        self.rotation[1] *= -1.0
        self.rotation[2] *= -1.0
        return self

    def _collect(self):
        verts, edges = [], []
        n = len(self.edges)
        for i, e in enumerate(self.edges):
            nxt = self.edges[(i + 1) % n]
            if np.linalg.norm(e.end - nxt.start) > 1e-6:
                raise ValueError(f"panel {self.name}: edge {i} does not close onto edge {(i + 1) % n}")
            verts.append([float(e.start[0]), float(e.start[1])])
            ej: Dict[str, Any] = {"endpoints": [i, (i + 1) % n]}
            if e.curvature() is not None:
                ej["curvature"] = e.curvature()
            edges.append(ej)
        spec = {"vertices": verts, "edges": edges, "translation": [float(x) for x in self.translation],
                "rotation": [float(x) for x in self.rotation], "label": self.label}
        return {self.name: spec}, self.stitching_rules.assembly()


class Component(BaseComponent):
    def __init__(self, name):
        super().__init__(name)
        self.subs: List[BaseComponent] = []

    def mirror(self, axis=(0, 1)):
        for s in self.subs:
            s.mirror(axis)
        return self

    def _collect(self):
        panels, stitches = {}, []
        for s in self.subs:
            p, st = s._collect()
            panels.update(p)
            stitches.extend(st)
        stitches.extend(self.stitching_rules.assembly())
        return panels, stitches

    def assembly(self):
        panels, stitches = self._collect()
        spec = {"pattern": {"panels": panels, "stitches": stitches},
                "properties": {"units_in_meter": 100, "curvature_coords": "relative", "generator": STUB_VERSION},
                "parameters": {}}
        return SimpleNamespace(spec=spec, name=self.name)


class BodyParametrizationBase:
    def __init__(self, param_file: Any = ""):
        self.params: Dict[str, float] = {}
        if isinstance(param_file, dict):
            self.params = dict(param_file.get("body", param_file))
        elif param_file:
            import yaml
            d = yaml.safe_load(Path(param_file).read_text())
            self.params = dict(d.get("body", d))
        self.eval_dependencies()

    def __getitem__(self, key):
        return self.params[key]

    def eval_dependencies(self, key=None):
        pass


class BodyParameters(BodyParametrizationBase):
    def eval_dependencies(self, key=None):
        if "bust" in self.params:
            self.params["_bust_quarter"] = self.params["bust"] / 4.0


# namespaces mimicking pygarment's module layout (shared, so patching a class is global as in pygarment)
garmentcode = SimpleNamespace(
    base=SimpleNamespace(BaseComponent=BaseComponent),
    component=SimpleNamespace(Component=Component),
    panel=SimpleNamespace(Panel=Panel),
    edge=SimpleNamespace(Edge=Edge, CurveEdge=CurveEdge, EdgeSequence=EdgeSequence),
    edge_factory=SimpleNamespace(EdgeSeqFactory=EdgeSeqFactory),
    interface=SimpleNamespace(Interface=Interface),
    connector=SimpleNamespace(StitchingRule=StitchingRule, Stitches=Stitches),
    operators=SimpleNamespace(cut_into_edge=cut_into_edge, cut_corner=cut_corner),
    params=SimpleNamespace(BodyParametrizationBase=BodyParametrizationBase),
)
ops = garmentcode.operators   # programs call ops.<fn> at call time, so patched functions are used


# ---------------------------------------------------------------------------------------------
# garment programs (cm)
# ---------------------------------------------------------------------------------------------
def _d(design, *path):
    node = design
    for p in path:
        node = node[p]
    return node["v"]


class ShirtTorso(Panel):
    """Front or back torso half: CF/CB at x=0, side at x=w. Edges: hem, side, armhole, shoulder, neck, centre."""

    def __init__(self, name, body, design, back=False):
        super().__init__(name)
        dw = _d(design, "shirt", "dart_width")
        w = body["bust"] / 4 + _d(design, "shirt", "ease")
        hs = body["waist_line"] + _d(design, "shirt", "length")
        top = hs + body["armscye_depth"]
        sx, nx = body["shoulder_w"] / 2, body["neck_w"] / 2
        drop = dw if back else 0      # back side is shorter by the front dart intake; shoulder line follows
        verts = [[0, 0], [w, 0], [w, hs - drop], [sx, top - drop], [nx, top + 2 - drop], [0, top - drop - (2 if back else 6)]]
        self.edges = EdgeSeqFactory.from_verts(*verts, loop=True)
        _, self.e_side, self.e_arm, self.e_sh, self.e_neck, self.e_c = list(self.edges)
        self.side = EdgeSequence(self.e_side)
        if not back:
            shape = EdgeSeqFactory.dart_shape(dw, depth=_d(design, "shirt", "dart_depth"))
            new_edges, dart_edges, int_edges = ops.cut_into_edge(shape, self.e_side, offset=hs * 0.6, right=True)
            self.edges.substitute(self.e_side, new_edges)
            self.stitching_rules.append((Interface(self, dart_edges[0]), Interface(self, dart_edges[1])))
            self.side = int_edges
        self.translation = np.array([0.0, 100.0, -15.0 if back else 15.0])
        self.rotation = np.array([0.0, 180.0 if back else 0.0, 0.0])


class Sleeve(Panel):
    """Edges: cuff, underarm (right), cap back, cap front, underarm (left)."""

    def __init__(self, name, body, design):
        super().__init__(name)
        W = body["bicep"] + _d(design, "sleeve", "width_ease")
        L = body["arm_length"] * _d(design, "sleeve", "length")
        ch = _d(design, "sleeve", "cap_height")
        wr = body["wrist"] + _d(design, "sleeve", "wrist_ease")
        self.edges = EdgeSeqFactory.from_verts([(W - wr) / 2, 0], [(W + wr) / 2, 0], [W, L], [W / 2, L + ch], [0, L], loop=True)
        _, self.e_ua_r, self.e_cap_back, self.e_cap_front, self.e_ua_l = list(self.edges)
        self.stitching_rules.append((Interface(self, self.e_ua_r), Interface(self, self.e_ua_l)))
        self.translation = np.array([40.0, 110.0, 0.0])
        self.rotation = np.array([0.0, 90.0, 0.0])


class ShirtHalf(Component):
    def __init__(self, side, body, design):
        super().__init__(f"{side}_shirt_half")
        self.front = ShirtTorso(f"{side}_front", body, design, back=False)
        self.back = ShirtTorso(f"{side}_back", body, design, back=True)
        self.sleeve = Sleeve(f"{side}_sleeve", body, design)
        ease = _d(design, "sleeve", "cap_ease")
        for panel, cap in ((self.front, self.sleeve.e_cap_front), (self.back, self.sleeve.e_cap_back)):
            new_edges, _, _ = ops.cut_corner(EdgeSequence(cap), Interface(panel, panel.e_arm), ease=ease)
            panel.edges.substitute(panel.e_arm, new_edges)
            panel.e_arm = new_edges[0]
        self.subs = [self.front, self.back, self.sleeve]
        self.stitching_rules.append((Interface(self.front, self.front.side), Interface(self.back, self.back.side)))
        self.stitching_rules.append((Interface(self.front, self.front.e_sh), Interface(self.back, self.back.e_sh)))
        self.stitching_rules.append((Interface(self.sleeve, self.sleeve.e_cap_front), Interface(self.front, self.front.e_arm)))
        self.stitching_rules.append((Interface(self.sleeve, self.sleeve.e_cap_back), Interface(self.back, self.back.e_arm)))


class Shirt(Component):
    def __init__(self, name, body, design):
        super().__init__(name)
        self.right = ShirtHalf("right", body, design)
        self.left = ShirtHalf("left", body, design).mirror()
        self.subs = [self.right, self.left]
        self.stitching_rules.append((Interface(self.right.front, self.right.front.e_c), Interface(self.left.front, self.left.front.e_c)))
        self.stitching_rules.append((Interface(self.right.back, self.right.back.e_c), Interface(self.left.back, self.left.back.e_c)))


class GatherPanel(Panel):
    """Trapezoid skirt panel; the top edge is `ruffle` times the waistband piece."""

    def __init__(self, name, body, design, wb_len):
        super().__init__(name)
        top = wb_len * _d(design, "skirt", "ruffle")
        f = _d(design, "skirt", "flare")
        L = body["hips_line"] + _d(design, "skirt", "length")
        Wb = top + 2 * f
        self.edges = EdgeSeqFactory.from_verts([0, 0], [Wb, 0], [Wb - f, L], [f, L], loop=True)
        self.e_hem, self.e_r, self.e_top, self.e_l = list(self.edges)


class BandPanel(Panel):
    def __init__(self, name, length, height):
        super().__init__(name)
        self.edges = EdgeSeqFactory.from_verts([0, 0], [length, 0], [length, height], [0, height], loop=True)
        self.e_bottom, self.e_r, self.e_top, self.e_l = list(self.edges)


class GatheredSkirt(Component):
    def __init__(self, name, body, design):
        super().__init__(name)
        wb_len = body["waist"] / 2 + _d(design, "waistband", "ease")
        h = _d(design, "waistband", "width")
        r = _d(design, "skirt", "ruffle")
        self.sf = GatherPanel("skirt_front", body, design, wb_len)
        self.sb = GatherPanel("skirt_back", body, design, wb_len)
        self.wf = BandPanel("wb_front", wb_len, h)
        self.wb = BandPanel("wb_back", wb_len, h)
        self.sf.translation, self.sb.translation = np.array([0.0, 60.0, 20.0]), np.array([0.0, 60.0, -20.0])
        self.wf.translation, self.wb.translation = np.array([0.0, 110.0, 20.0]), np.array([0.0, 110.0, -20.0])
        self.subs = [self.sf, self.sb, self.wf, self.wb]
        rules = self.stitching_rules
        rules.append((Interface(self.sf, self.sf.e_top, ruffle=r), Interface(self.wf, self.wf.e_bottom)))
        rules.append((Interface(self.sb, self.sb.e_top, ruffle=r), Interface(self.wb, self.wb.e_bottom)))
        rules.append((Interface(self.sf, self.sf.e_r), Interface(self.sb, self.sb.e_l)))
        rules.append((Interface(self.sf, self.sf.e_l), Interface(self.sb, self.sb.e_r)))
        rules.append((Interface(self.wf, self.wf.e_r), Interface(self.wb, self.wb.e_l)))
        rules.append((Interface(self.wf, self.wf.e_l), Interface(self.wb, self.wb.e_r)))


class SkirtQuarter(Panel):
    """CF/CB at x=0. Edges: hem, side lower, side upper, waist (darted), centre."""

    def __init__(self, name, body, design):
        super().__init__(name)
        dw = _d(design, "skirt", "dart_width")
        w = body["hips"] / 4 + _d(design, "skirt", "ease")
        hl = body["hips_line"]
        L = hl + _d(design, "skirt", "length")
        wt = body["waist"] / 4 + _d(design, "waistband", "ease") + dw
        self.edges = EdgeSeqFactory.from_verts([0, 0], [w, 0], [w, hl], [wt, L], [0, L], loop=True)
        self.e_hem, self.e_s1, self.e_s2, e_waist, self.e_c = list(self.edges)
        shape = EdgeSeqFactory.dart_shape(dw, depth=_d(design, "skirt", "dart_depth"))
        new_edges, dart_edges, int_edges = ops.cut_into_edge(shape, e_waist, offset=wt / 2, right=True)
        self.edges.substitute(e_waist, new_edges)
        self.stitching_rules.append((Interface(self, dart_edges[0]), Interface(self, dart_edges[1])))
        self.waist = int_edges


class SkirtHalf(Component):
    def __init__(self, side, body, design):
        super().__init__(f"{side}_skirt_half")
        self.front = SkirtQuarter(f"{side}_front", body, design)
        self.back = SkirtQuarter(f"{side}_back", body, design)
        self.front.translation, self.back.translation = np.array([0.0, 60.0, 15.0]), np.array([0.0, 60.0, -15.0])
        self.back.rotation = np.array([0.0, 180.0, 0.0])
        self.subs = [self.front, self.back]
        self.stitching_rules.append((Interface(self.front, self.front.e_s1), Interface(self.back, self.back.e_s1)))
        self.stitching_rules.append((Interface(self.front, self.front.e_s2), Interface(self.back, self.back.e_s2)))


class DartSkirt(Component):
    def __init__(self, name, body, design):
        super().__init__(name)
        self.right = SkirtHalf("right", body, design)
        self.left = SkirtHalf("left", body, design).mirror()
        Lw = body["waist"] + 4 * _d(design, "waistband", "ease")
        self.band = BandPanel("waistband", Lw, _d(design, "waistband", "width"))
        self.band.translation = np.array([-Lw / 2, 125.0, 20.0])
        self.subs = [self.right, self.left, self.band]
        waist = Interface.from_multiple(Interface(self.right.front, self.right.front.waist),
                                        Interface(self.left.front, self.left.front.waist),
                                        Interface(self.left.back, self.left.back.waist),
                                        Interface(self.right.back, self.right.back.waist))
        rules = self.stitching_rules
        rules.append((Interface(self.band, self.band.e_bottom), waist))
        rules.append((Interface(self.band, self.band.e_r), Interface(self.band, self.band.e_l)))
        rules.append((Interface(self.right.front, self.right.front.e_c), Interface(self.left.front, self.left.front.e_c)))
        rules.append((Interface(self.right.back, self.right.back.e_c), Interface(self.left.back, self.left.back.e_c)))


PROGRAMS = {"shirt": Shirt, "gathered_skirt": GatheredSkirt, "dart_skirt": DartSkirt}


class MetaGarment(Component):
    """Dispatches on design['meta']['garment']['v'] (GarmentCode's MetaGarment dispatches on meta.upper/bottom)."""

    def __init__(self, name, body, design):
        super().__init__(name)
        kind = design["meta"]["garment"]["v"]
        self.subs = [PROGRAMS[str(kind)](str(kind), body, design)]

    def assembly(self):
        pat = super().assembly()
        pat.spec["parameters"] = {}
        return pat


assets = SimpleNamespace(
    garment_programs=SimpleNamespace(meta_garment=SimpleNamespace(MetaGarment=MetaGarment)),
    bodies=SimpleNamespace(body_params=SimpleNamespace(BodyParameters=BodyParameters)),
)


# ---------------------------------------------------------------------------------------------
# design / body sampling
# ---------------------------------------------------------------------------------------------
NEUTRAL_BODY = {"height": 171.0, "bust": 92.0, "waist": 76.0, "hips": 98.0, "waist_line": 40.0, "hips_line": 20.0,
                "armscye_depth": 20.0, "shoulder_w": 38.0, "neck_w": 16.0, "bicep": 30.0, "arm_length": 58.0,
                "wrist": 16.0}

DESIGN_SPACE = {   # (default, lo, hi) in cm or ratio; GarmentCode leaf format {'v', 'range', 'type', 'default_prob'}
    "shirt": {"ease": (2.0, 1.0, 3.5), "length": (5.0, 2.0, 10.0), "dart_width": (3.0, 2.0, 4.0), "dart_depth": (8.0, 6.0, 10.0)},
    "sleeve": {"width_ease": (10.0, 9.0, 11.0), "length": (0.9, 0.6, 1.0), "cap_height": (16.0, 15.5, 17.5),
               "cap_ease": (0.03, 0.0, 0.05), "wrist_ease": (6.0, 4.0, 8.0)},
    "skirt": {"ruffle": (1.5, 1.2, 2.0), "flare": (5.0, 0.0, 10.0), "length": (40.0, 30.0, 60.0), "ease": (1.0, 0.5, 2.0),
              "dart_width": (3.0, 2.0, 4.0), "dart_depth": (10.0, 8.0, 12.0)},
    "waistband": {"ease": (1.0, 0.5, 2.0), "width": (4.0, 3.0, 6.0)},
}
_GARMENT_GROUPS = {"shirt": ("shirt", "sleeve"), "gathered_skirt": ("skirt", "waistband"), "dart_skirt": ("skirt", "waistband")}


def sample_design(kind: str, rng: Optional[np.random.Generator] = None, default_prob: float = 0.5) -> Dict[str, Any]:
    """GarmentCodeData-style design dict: each leaf is {'v', 'range', 'type', 'default_prob'}; the default
    is drawn with probability `default_prob`, otherwise uniform in range (GCD Sec. 3.2)."""
    design: Dict[str, Any] = {"meta": {"garment": {"v": kind, "range": list(PROGRAMS), "type": "select"}}}
    for group in _GARMENT_GROUPS[kind]:
        design[group] = {}
        for k, (dv, lo, hi) in DESIGN_SPACE[group].items():
            v = dv if rng is None or rng.random() < default_prob else float(np.round(rng.uniform(lo, hi), 3))
            design[group][k] = {"v": v, "range": [lo, hi], "type": "float", "default_prob": default_prob}
    return design


def sample_body(rng: np.random.Generator, spread: float = 0.04) -> Dict[str, float]:
    return {k: float(np.round(v * (1.0 + rng.uniform(-spread, spread)), 2)) for k, v in NEUTRAL_BODY.items()}


class FakePygarment:
    """Module-like object with pygarment's attribute layout (see module docstring)."""

    __name__ = "fake_pygarment"
    __version__ = STUB_VERSION

    def __init__(self):
        self.garmentcode = garmentcode
        self.assets = assets
        self.ops = ops
        self.Panel, self.Component, self.Interface = Panel, Component, Interface
        self.EdgeSeqFactory, self.StitchingRule = EdgeSeqFactory, StitchingRule
        self.MetaGarment, self.BodyParameters = MetaGarment, BodyParameters

    # convenience (no hooks involved)
    def build_spec(self, design: Dict[str, Any], body: Dict[str, float], name: str = "garment") -> Dict[str, Any]:
        spec = MetaGarment(name, BodyParameters(dict(body)), design).assembly().spec
        return json.loads(json.dumps(spec))

    sample_design = staticmethod(sample_design)
    sample_body = staticmethod(sample_body)
    neutral_body = staticmethod(lambda: dict(NEUTRAL_BODY))


# ---------------------------------------------------------------------------------------------
# GarmentCodeData-v2-like folder tree
# ---------------------------------------------------------------------------------------------
def write_fake_gcd(root, n_designs: int = 6, n_random_bodies: int = 3, seed: int = 0,
                   kinds: Sequence[str] = ("shirt", "gathered_skirt", "dart_skirt")) -> List[Path]:
    """Write `n_designs` designs, each fitted to the neutral body (default_body/) and to one of
    `n_random_bodies` random bodies (random_body/), in GCD v2 style. Returns the garment folders."""
    import yaml
    root = Path(root)
    rng = np.random.default_rng(seed)
    fake = FakePygarment()
    bodies = [sample_body(rng) for _ in range(n_random_bodies)]
    dirs: List[Path] = []
    for i in range(n_designs):
        kind = kinds[i % len(kinds)]
        design = sample_design(kind, rng)
        did = f"rand_{kind[:2].upper()}{i:05d}"
        for sub, body in (("default_body", dict(NEUTRAL_BODY)), ("random_body", bodies[i % n_random_bodies])):
            gdir = root / "garments_fake_0" / sub / did
            gdir.mkdir(parents=True, exist_ok=True)
            spec = fake.build_spec(design, body, name=did)
            (gdir / f"{did}_specification.json").write_text(json.dumps(spec, indent=1))
            (gdir / f"{did}_design_params.yaml").write_text(yaml.safe_dump({"design": design}, sort_keys=False))
            (gdir / f"{did}_body_measurements.yaml").write_text(yaml.safe_dump({"body": body}, sort_keys=False))
            dirs.append(gdir)
    return dirs
