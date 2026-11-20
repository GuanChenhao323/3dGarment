"""ASTM D6673 (AAMA-292 compatible) DXF writer and reader, pure python.

Layers are written by NUMBER (D6673 §layer table):
   1 cut line (piece boundary) + piece system text      2 turn points        3 curve points
   4 notches (POINT: 30 depth, 39 width, 50 angle)       6 mirror / fold line 7 grain line
   8 internal lines, not cut                             13 drill holes       14 sew line
   15 annotation text                                    80-83 typed notches (T, castle, check, U)
One BLOCK per piece (no nesting), one INSERT per block in ENTITIES, Style System Text on layer 1 at (0, 0).
Entities are R12 (AC1009): POLYLINE/VERTEX/SEQEND, LINE, POINT, TEXT. The reader also accepts LWPOLYLINE.
Coordinates: METRIC = mm with 2 decimals, ENGLISH = inches with 4 decimals (read back into mm).
ezdxf is not required; `ezdxf_crosscheck(path)` uses it when installed.
"""
from __future__ import annotations

from pathlib import Path
from decimal import Decimal
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .compiler import CompiledPattern, COMPILE_VERSION, compile_pattern
from .profile import CompileProfile
from . import geom

LAYER_CUT, LAYER_TURN, LAYER_CURVE, LAYER_NOTCH, LAYER_MIRROR, LAYER_GRAIN = "1", "2", "3", "4", "6", "7"
LAYER_INTERNAL, LAYER_DRILL, LAYER_SEW, LAYER_ANNOT = "8", "13", "14", "15"
ASTM_LAYERS = [str(i) for i in range(1, 16)] + ["80", "81", "82", "83", "84", "85", "86", "87"]
STYLE_KEYS = ("Style Name", "Creation Date", "Creation Time", "Author", "Sample Size", "Grade Rule Table", "Units",
              "ASTM/D13 Proposal 1 Version", "Curve Tolerance")
PIECE_KEYS = ("Piece Name", "Quantity", "Rotation", "Flip", "Tilt", "Fold", "Material")
TEXT_HEIGHT_MM = 5.0


class _W:
    def __init__(self, nd: int, scale: float):
        self.lines: List[str] = []
        self.nd = nd
        self.scale = scale

    def pair(self, code: int, value) -> None:
        self.lines.append(f"{code:>3d}")
        self.lines.append(str(value))

    def num(self, v: float) -> str:
        return f"{float(v) * self.scale:.{self.nd}f}"

    def xy(self, p, z: float = 0.0, base: int = 10) -> None:
        self.pair(base, self.num(p[0]))
        self.pair(base + 10, self.num(p[1]))
        self.pair(base + 20, self.num(z))

    def polyline(self, layer: str, pts: np.ndarray, closed: bool = True) -> None:
        if layer == LAYER_CUT and closed:
            # Quantization can collapse distinct source corners to the same DXF point.
            # Compare the actual written grid, including signed zero, not source distance.
            kept, keys = [], []
            for p in pts:
                key = (Decimal(self.num(p[0])), Decimal(self.num(p[1])))
                if not keys or key != keys[-1]:
                    kept.append(p)
                    keys.append(key)
            if len(keys) > 1 and keys[-1] == keys[0]:
                kept.pop()
                keys.pop()
            if len(set(keys)) < 3:
                raise ValueError("cut boundary has fewer than three distinct vertices at DXF precision")
            pts = np.asarray(kept)
        self.pair(0, "POLYLINE"); self.pair(8, layer); self.pair(66, 1)
        self.pair(10, "0.0"); self.pair(20, "0.0"); self.pair(30, "0.0")
        self.pair(70, 1 if closed else 0)
        for p in pts:
            self.pair(0, "VERTEX"); self.pair(8, layer); self.xy(p)
        self.pair(0, "SEQEND"); self.pair(8, layer)

    def line(self, layer: str, a, b) -> None:
        self.pair(0, "LINE"); self.pair(8, layer); self.xy(a); self.xy(b, base=11)

    def point(self, layer: str, p, depth: float = 0.0, width: float = 0.0, angle: Optional[float] = None) -> None:
        self.pair(0, "POINT"); self.pair(8, layer)
        self.pair(10, self.num(p[0])); self.pair(20, self.num(p[1])); self.pair(30, self.num(depth))
        if width:
            self.pair(39, self.num(width))
        if angle is not None:
            self.pair(50, f"{float(angle) % 360.0:.2f}")

    def text(self, layer: str, p, s: str, height: float = TEXT_HEIGHT_MM) -> None:
        self.pair(0, "TEXT"); self.pair(8, layer); self.xy(p)
        self.pair(40, self.num(height))
        self.pair(1, _ascii(s))

    def dump(self) -> str:
        return "\n".join(self.lines) + "\n"


def _ascii(s: str) -> str:
    return str(s).encode("ascii", "replace").decode("ascii").replace("\n", " ")


# ------------------------------------------------------------------------------------------------
# writer
# ------------------------------------------------------------------------------------------------
def write_dxf(compiled: CompiledPattern, path: Union[str, Path]) -> Dict[str, Any]:
    """Write an ASTM D6673 DXF. Returns export metadata (block names and entity counts)."""
    prof = compiled.profile
    w = _W(prof.decimals, prof.unit_scale)
    pieces = list(compiled.pieces.values())
    allpts = np.vstack([p.cutline.value for p in pieces]) if pieces else np.zeros((1, 2))
    # header
    w.pair(999, f"sewable compile_version {COMPILE_VERSION}")
    w.pair(0, "SECTION"); w.pair(2, "HEADER")
    w.pair(9, "$ACADVER"); w.pair(1, "AC1009")
    w.pair(9, "$INSBASE"); w.xy((0.0, 0.0))
    w.pair(9, "$EXTMIN"); w.xy(allpts.min(axis=0))
    w.pair(9, "$EXTMAX"); w.xy(allpts.max(axis=0))
    w.pair(0, "ENDSEC")
    # tables
    w.pair(0, "SECTION"); w.pair(2, "TABLES")
    w.pair(0, "TABLE"); w.pair(2, "LTYPE"); w.pair(70, 1)
    w.pair(0, "LTYPE"); w.pair(2, "CONTINUOUS"); w.pair(70, 0); w.pair(3, "Solid line"); w.pair(72, 65)
    w.pair(73, 0); w.pair(40, "0.0")
    w.pair(0, "ENDTAB")
    w.pair(0, "TABLE"); w.pair(2, "LAYER"); w.pair(70, len(ASTM_LAYERS) + 1)
    for ly in ["0"] + ASTM_LAYERS:
        w.pair(0, "LAYER"); w.pair(2, ly); w.pair(70, 0); w.pair(62, 7); w.pair(6, "CONTINUOUS")
    w.pair(0, "ENDTAB")
    w.pair(0, "ENDSEC")
    # blocks
    w.pair(0, "SECTION"); w.pair(2, "BLOCKS")
    meta: Dict[str, Any] = {"path": str(path), "units": prof.units, "compile_version": COMPILE_VERSION, "blocks": {}}
    for pc in pieces:
        w.pair(0, "BLOCK"); w.pair(8, "0"); w.pair(2, pc.name); w.pair(70, 0)
        w.pair(10, "0.0"); w.pair(20, "0.0"); w.pair(30, "0.0"); w.pair(3, pc.name)
        w.polyline(LAYER_CUT, pc.cutline.value, True)
        if prof.emit_turn_points:
            for p in pc.turn_points:
                w.point(LAYER_TURN, p)
        if prof.emit_curve_points:
            for p in pc.curve_points:
                w.point(LAYER_CURVE, p)
        w.polyline(LAYER_SEW, pc.sewline.value, True)
        for nt in pc.notches:
            w.point(str(nt.layer), nt.xy, nt.depth, nt.width, nt.angle)
        g = pc.grain.value
        w.line(LAYER_GRAIN, g[0], g[1])
        if pc.fold is not None:
            w.line(LAYER_MIRROR, pc.fold.value[0], pc.fold.value[1])
        for d in pc.drills:
            w.point(LAYER_DRILL, d.value)
        # piece system text, stacked from the grain line start
        c = geom.centroid(pc.sewline.value)
        x0, y0 = c[0] + 8.0, c[1] + 4.0 * TEXT_HEIGHT_MM
        k = 0
        for key in PIECE_KEYS:
            if key in pc.text:
                w.text(LAYER_CUT, (x0, y0 - 1.6 * TEXT_HEIGHT_MM * k), f"{key}: {pc.text[key].value}")
                k += 1
        for a in pc.annotations:
            w.text(LAYER_ANNOT, (x0, y0 - 1.6 * TEXT_HEIGHT_MM * k), a.value, 0.6 * TEXT_HEIGHT_MM)
            k += 1
        w.pair(0, "ENDBLK"); w.pair(8, "0")
        meta["blocks"][pc.name] = {"panel": pc.panel, "n_cut": int(len(pc.cutline.value)), "n_sew": int(len(pc.sewline.value)),
                                   "n_notch": len(pc.notches)}
    w.pair(0, "ENDSEC")
    # entities: style system text at (0,0), then one INSERT per block laid out in a row
    w.pair(0, "SECTION"); w.pair(2, "ENTITIES")
    for i, key in enumerate(STYLE_KEYS):
        w.text(LAYER_CUT, (0.0, -1.6 * TEXT_HEIGHT_MM * i), f"{key}: {compiled.style[key].value}")
    x = 0.0
    for pc in pieces:
        lo, hi = pc.cutline.value.min(axis=0), pc.cutline.value.max(axis=0)
        w.pair(0, "INSERT"); w.pair(8, "0"); w.pair(2, pc.name)
        w.xy((x - lo[0], 100.0 - lo[1]))
        x += (hi[0] - lo[0]) + 50.0
    w.pair(0, "ENDSEC")
    w.pair(0, "EOF")
    Path(path).write_text(w.dump(), encoding="ascii")
    return meta


# ------------------------------------------------------------------------------------------------
# reader
# ------------------------------------------------------------------------------------------------
def _pairs(text: str):
    lines = text.splitlines()
    i = 0
    while i + 1 < len(lines):
        try:
            code = int(lines[i].strip())
        except ValueError:
            i += 1
            continue
        yield code, lines[i + 1].strip()
        i += 2


def _empty_block() -> Dict[str, Any]:
    return {"polylines": [], "lines": [], "points": [], "texts": [], "inserts": []}


def read_dxf(path: Union[str, Path]) -> Dict[str, Any]:
    """Parse an ASTM-style DXF. Coordinates are returned in mm (ENGLISH files are scaled by 25.4).

    Returns {'header': {var: [values]}, 'layers': [names], 'blocks': {name: {'polylines': [{'layer', 'closed',
    'pts'}], 'lines': [{'layer', 'a', 'b'}], 'points': [{'layer', 'xy', 'depth', 'width', 'angle'}],
    'texts': [{'layer', 'xy', 'text'}], 'inserts': [...]}}, 'inserts': [{'name', 'xy'}],
    'style_text': {key: value}, 'piece_text': {block: {key: value}}, 'entities': block-like dict of loose
    entities, 'units': 'METRIC' | 'ENGLISH' | None}."""
    text = Path(path).read_text(errors="replace")
    out: Dict[str, Any] = {"header": {}, "layers": [], "blocks": {}, "inserts": [], "style_text": {},
                           "piece_text": {}, "entities": _empty_block(), "units": None}
    section: Optional[str] = None
    cur_block: Optional[str] = None
    ent: Optional[Dict[Any, Any]] = None
    poly: Optional[Dict[str, Any]] = None
    hdr_var: Optional[str] = None
    table: Optional[str] = None

    def target() -> Dict[str, Any]:
        if cur_block is not None:
            return out["blocks"].setdefault(cur_block, _empty_block())
        return out["entities"]

    def f(e, k, d=0.0):
        try:
            return float(e.get(k, d))
        except (TypeError, ValueError):
            return d

    def flush():
        nonlocal ent, poly
        if ent is None:
            return
        t = ent["_type"]
        lay = ent.get(8, "0")
        if t == "VERTEX" and poly is not None:
            poly["pts"].append((f(ent, 10), f(ent, 20)))
        elif t == "SEQEND" and poly is not None:
            target()["polylines"].append({"layer": poly["layer"], "closed": poly["closed"], "pts": np.asarray(poly["pts"], float).reshape(-1, 2)})
            poly = None
        elif t == "LWPOLYLINE":
            xs, ys = ent.get("_x", []), ent.get("_y", [])
            target()["polylines"].append({"layer": lay, "closed": bool(int(f(ent, 70)) & 1),
                                          "pts": np.column_stack([xs, ys]).astype(float) if xs else np.zeros((0, 2))})
        elif t == "LINE":
            target()["lines"].append({"layer": lay, "a": (f(ent, 10), f(ent, 20)), "b": (f(ent, 11), f(ent, 21))})
        elif t == "POINT":
            target()["points"].append({"layer": lay, "xy": (f(ent, 10), f(ent, 20)), "depth": f(ent, 30),
                                       "width": f(ent, 39), "angle": f(ent, 50)})
        elif t == "TEXT":
            target()["texts"].append({"layer": lay, "xy": (f(ent, 10), f(ent, 20)), "text": ent.get(1, "")})
        elif t == "INSERT":
            rec = {"name": ent.get(2, ""), "xy": (f(ent, 10), f(ent, 20)), "layer": lay}
            if cur_block is not None:
                target()["inserts"].append(rec)
            else:
                out["inserts"].append(rec)
        elif t == "LAYER" and section == "TABLES":
            out["layers"].append(ent.get(2, ""))
        ent = None

    for code, val in _pairs(text):
        if code == 0:
            flush()
            if val == "SECTION":
                ent = {"_type": "SECTION"}
            elif val == "ENDSEC":
                section, hdr_var = None, None
            elif val == "BLOCK":
                ent = {"_type": "BLOCK"}
            elif val == "ENDBLK":
                cur_block = None
            elif val == "POLYLINE":
                poly = {"layer": "0", "closed": False, "pts": []}
                ent = {"_type": "POLYLINE"}
            elif val == "TABLE":
                ent = {"_type": "TABLE"}
            elif val == "ENDTAB":
                table = None
            else:
                ent = {"_type": val}
            continue
        if section == "HEADER" and code == 9:
            hdr_var = val
            out["header"][hdr_var] = []
            continue
        if section == "HEADER" and hdr_var is not None:
            out["header"][hdr_var].append(val)
            continue
        if ent is None:
            continue
        typ = ent["_type"]
        if typ == "SECTION" and code == 2:
            section = val
            ent = None
        elif typ == "TABLE" and code == 2:
            table = val
            ent = None
        elif typ == "BLOCK" and code == 2:
            cur_block = val
            out["blocks"].setdefault(val, _empty_block())
        elif typ == "POLYLINE" and poly is not None:
            if code == 8:
                poly["layer"] = val
            elif code == 70:
                poly["closed"] = bool(int(float(val)) & 1)
        elif typ == "LWPOLYLINE" and code in (10, 20):
            ent.setdefault("_x" if code == 10 else "_y", []).append(float(val))
        else:
            ent[code] = val
    flush()
    # system text
    for t in out["entities"]["texts"]:
        if t["layer"] == LAYER_CUT and ":" in t["text"]:
            k, v = t["text"].split(":", 1)
            out["style_text"][k.strip()] = v.strip()
    for name, blk in out["blocks"].items():
        pt = {}
        for t in blk["texts"]:
            if t["layer"] == LAYER_CUT and ":" in t["text"]:
                k, v = t["text"].split(":", 1)
                pt[k.strip()] = v.strip()
        out["piece_text"][name] = pt
    units = out["style_text"].get("Units")
    out["units"] = units.upper() if units else None
    if out["units"] == "ENGLISH":
        _scale_all(out, 25.4)
    return out


def as_legacy_tuples(d: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a `read_dxf` dict to the tuple schema of the week-0 prototype / pipeline minimal reader:
    polylines (layer, closed, pts), points (layer, xy), texts (layer, xy, text). Coordinates are ALREADY in mm
    (`converted_to_mm` = True): a consumer must not rescale ENGLISH files again."""
    def blk(b):
        return {"polylines": [(p["layer"], p["closed"], p["pts"]) for p in b["polylines"]],
                "points": [(p["layer"], p["xy"]) for p in b["points"]],
                "texts": [(t["layer"], t["xy"], t["text"]) for t in b["texts"]],
                "lines": [(ln["layer"], ln["a"], ln["b"]) for ln in b["lines"]]}
    return {"header": {k: (v[0] if len(v) == 1 else v) for k, v in d["header"].items()},
            "blocks": {k: blk(b) for k, b in d["blocks"].items()}, "entities": blk(d["entities"]),
            "units": d["units"], "converted_to_mm": True}


def _scale_all(d: Dict[str, Any], s: float) -> None:
    def blk(b):
        for p in b["polylines"]:
            p["pts"] = p["pts"] * s
        for ln in b["lines"]:
            ln["a"] = (ln["a"][0] * s, ln["a"][1] * s)
            ln["b"] = (ln["b"][0] * s, ln["b"][1] * s)
        for pt in b["points"]:
            pt["xy"] = (pt["xy"][0] * s, pt["xy"][1] * s)
            pt["depth"] *= s
            pt["width"] *= s
    for b in d["blocks"].values():
        blk(b)
    blk(d["entities"])


# ------------------------------------------------------------------------------------------------
# round trip
# ------------------------------------------------------------------------------------------------
def compare_compiled(compiled: CompiledPattern, d: Dict[str, Any], tol_mm: float = 0.5, level: str = "T3",
                     prefix: str = "roundtrip") -> list:
    """Items comparing a read-back DXF dict against the compiled geometry it was written from."""
    from ..check.report import Item  # lazy: check imports compile
    items = []
    blocks = d["blocks"]
    nb = len(compiled.pieces)
    items.append(Item(level, f"{prefix}_piece_count", "pass" if len(blocks) == nb else "fail",
                      {"written": nb, "read": len(blocks)}, float(len(blocks)), float(nb), "",
                      "" if len(blocks) == nb else "block count differs from compiled piece count"))
    for pc in compiled.pieces.values():
        ids = {"panel": pc.panel, "block": pc.name}
        blk = blocks.get(pc.name)
        if blk is None:
            items.append(Item(level, f"{prefix}_block", "fail", ids, message="block missing in read-back DXF"))
            continue
        for layer, ref, label in ((LAYER_SEW, pc.sewline.value, "sewline"), (LAYER_CUT, pc.cutline.value, "cutline")):
            polys = [p["pts"] for p in blk["polylines"] if p["layer"] == layer]
            if not polys:
                items.append(Item(level, f"{prefix}_{label}", "fail", ids, None, tol_mm, "mm", f"no layer-{layer} polyline"))
                continue
            dev = geom.hausdorff(polys[0], ref, True)
            items.append(Item(level, f"{prefix}_{label}", "pass" if dev <= tol_mm else "fail", ids, dev, tol_mm, "mm",
                              "" if dev <= tol_mm else f"{label} moved beyond tolerance on round trip"))
        notch_layers = {str(n.layer) for n in pc.notches} | {LAYER_NOTCH}
        pts = [p for p in blk["points"] if p["layer"] in notch_layers]
        st = "pass" if len(pts) == len(pc.notches) else "fail"
        dev = 0.0
        if pc.notches and pts:
            P = np.asarray([p["xy"] for p in pts])
            dev = float(max(np.min(np.linalg.norm(P - n.xy[None], axis=1)) for n in pc.notches))
            if dev > tol_mm:
                st = "fail"
        items.append(Item(level, f"{prefix}_notches", st, {**ids, "written": len(pc.notches), "read": len(pts)}, dev, tol_mm,
                          "mm", "" if st == "pass" else "notch count or position differs"))
        grains = [ln for ln in blk["lines"] if ln["layer"] == LAYER_GRAIN]
        items.append(Item(level, f"{prefix}_grain", "pass" if grains else "fail", ids, float(len(grains)), 1.0, "",
                          "" if grains else "grain line missing"))
        pt = d["piece_text"].get(pc.name, {})
        miss = [k for k in PIECE_KEYS if k not in pt]
        items.append(Item(level, f"{prefix}_piece_text", "pass" if not miss else "fail", {**ids, "missing": miss},
                          float(len(miss)), 0.0, "", "" if not miss else "piece system text keys missing"))
    return items


def roundtrip(pattern, graph, path: Union[str, Path], tol_mm: float = 0.5,
              profile: Optional[CompileProfile] = None) -> list:
    """Compile, write, read back, compare. Returns T3 Items."""
    compiled = compile_pattern(pattern, graph, profile)
    write_dxf(compiled, path)
    d = read_dxf(path)
    return compare_compiled(compiled, d, tol_mm)


def ezdxf_crosscheck(path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Optional: open the file with ezdxf (if installed) and count blocks / entities per layer."""
    try:
        import ezdxf  # type: ignore
    except ImportError:
        return None
    doc = ezdxf.readfile(str(path))
    out = {"blocks": {}, "audit_errors": len(doc.audit().errors)}
    for blk in doc.blocks:
        if blk.name.startswith("*"):
            continue
        counts: Dict[str, int] = {}
        for e in blk:
            counts[e.dxf.layer] = counts.get(e.dxf.layer, 0) + 1
        out["blocks"][blk.name] = counts
    return out
