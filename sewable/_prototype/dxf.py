"""ASTM D6673 (AAMA-292 compatible) DXF writer + reader, dependency-free.

Layer map (ASTM D6673): 1 piece boundary (cut line) + piece system text, 2 turn points, 3 curve points,
4 notches (POINT: 30 depth, 39 width, 50 angle), 6 mirror line, 7 grain line (2-point LINE),
8 internal lines, 13 drill holes, 14 sew lines, 15 annotation text, 80-83 typed notches, 84 validation curve.
One BLOCK per piece (no nesting), one INSERT per block, style system text at (0,0) on layer 1.
Units METRIC -> mm with 2 decimals. File flavour: AC1009 (R12) entities (POLYLINE/VERTEX/SEQEND, LINE,
POINT, TEXT), which both Gerber and CLO/Browzwear/Style3D accept.

The reader parses back exactly what the writer emits (plus Seamly2D-style AAMA exports in the same
layer convention) — enough for round-trip checks; it is not a general CAD DXF parser.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union

import numpy as np

from .allowance import compile_pattern, CompileProfile, PieceGeometry
from ..core.pattern import Pattern

LAYER_CUT, LAYER_TURN, LAYER_CURVE, LAYER_NOTCH, LAYER_MIRROR, LAYER_GRAIN = "1", "2", "3", "4", "6", "7"
LAYER_INTERNAL, LAYER_DRILL, LAYER_SEW, LAYER_TEXT = "8", "13", "14", "15"
ALL_LAYERS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "80", "81", "82", "83", "84"]


def _f(v: float, nd: int = 2) -> str:
    return f"{float(v):.{nd}f}"


class _W:
    def __init__(self):
        self.lines: List[str] = []

    def pair(self, code: int, value) -> None:
        self.lines.append(str(code))
        self.lines.append(str(value))

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def _polyline(w: _W, layer: str, pts: np.ndarray, closed: bool = True, nd: int = 2) -> None:
    w.pair(0, "POLYLINE")
    w.pair(8, layer)
    w.pair(66, 1)
    w.pair(70, 1 if closed else 0)
    for p in pts:
        w.pair(0, "VERTEX")
        w.pair(8, layer)
        w.pair(10, _f(p[0], nd))
        w.pair(20, _f(p[1], nd))
        w.pair(30, "0.0")
    w.pair(0, "SEQEND")
    w.pair(8, layer)


def _line(w: _W, layer: str, a, b, nd: int = 2) -> None:
    w.pair(0, "LINE")
    w.pair(8, layer)
    w.pair(10, _f(a[0], nd)); w.pair(20, _f(a[1], nd)); w.pair(30, "0.0")
    w.pair(11, _f(b[0], nd)); w.pair(21, _f(b[1], nd)); w.pair(31, "0.0")


def _point(w: _W, layer: str, xy, depth: float = 0.0, width: float = 0.0, angle: float = 0.0, nd: int = 2) -> None:
    w.pair(0, "POINT")
    w.pair(8, layer)
    w.pair(10, _f(xy[0], nd)); w.pair(20, _f(xy[1], nd)); w.pair(30, _f(depth, nd))
    if width:
        w.pair(39, _f(width, nd))
    w.pair(50, _f(angle, 2))


def _text(w: _W, layer: str, xy, s: str, height: float = 5.0, nd: int = 2) -> None:
    w.pair(0, "TEXT")
    w.pair(8, layer)
    w.pair(10, _f(xy[0], nd)); w.pair(20, _f(xy[1], nd)); w.pair(30, "0.0")
    w.pair(40, _f(height, 2))
    w.pair(1, s)


def write_dxf(pattern: Pattern, path: Union[str, Path], prof: Optional[CompileProfile] = None,
              pieces: Optional[Dict[str, PieceGeometry]] = None, write_sew_line: bool = True) -> Dict[str, Any]:
    """Compile `pattern` and write an ASTM D6673 DXF. Returns export metadata (counts per piece)."""
    prof = prof or CompileProfile()
    pieces = pieces or compile_pattern(pattern, prof)
    nd = 2 if prof.units == "METRIC" else 4
    w = _W()
    # ---- HEADER
    allpts = np.vstack([pg.cut for pg in pieces.values()]) if pieces else np.zeros((1, 2))
    w.pair(0, "SECTION"); w.pair(2, "HEADER")
    w.pair(9, "$ACADVER"); w.pair(1, "AC1009")
    w.pair(9, "$EXTMIN"); w.pair(10, _f(allpts[:, 0].min(), nd)); w.pair(20, _f(allpts[:, 1].min(), nd)); w.pair(30, "0.0")
    w.pair(9, "$EXTMAX"); w.pair(10, _f(allpts[:, 0].max(), nd)); w.pair(20, _f(allpts[:, 1].max(), nd)); w.pair(30, "0.0")
    w.pair(0, "ENDSEC")
    # ---- TABLES (layers)
    w.pair(0, "SECTION"); w.pair(2, "TABLES")
    w.pair(0, "TABLE"); w.pair(2, "LAYER"); w.pair(70, len(ALL_LAYERS))
    for ly in ALL_LAYERS:
        w.pair(0, "LAYER"); w.pair(2, ly); w.pair(70, 0); w.pair(62, 7); w.pair(6, "CONTINUOUS")
    w.pair(0, "ENDTAB")
    w.pair(0, "ENDSEC")
    # ---- BLOCKS
    w.pair(0, "SECTION"); w.pair(2, "BLOCKS")
    meta: Dict[str, Any] = {"pieces": {}, "units": prof.units}
    for name, pg in pieces.items():
        w.pair(0, "BLOCK"); w.pair(8, "0"); w.pair(2, name); w.pair(70, 0)
        w.pair(10, "0.0"); w.pair(20, "0.0"); w.pair(30, "0.0"); w.pair(3, name)
        _polyline(w, LAYER_CUT, pg.cut, True, nd)
        if write_sew_line:
            _polyline(w, LAYER_SEW, pg.sew, True, nd)
        # turn points: panel vertices (edge starts) on layer 2
        starts = [0] + [int(i + 1) for i in range(len(pg.seg_edge) - 1) if pg.seg_edge[i + 1] != pg.seg_edge[i]]
        for i in starts:
            _point(w, LAYER_TURN, pg.sew[i], nd=nd)
        for nt in pg.notches:
            width = 2 * nt["depth_mm"] if nt.get("type") == "V" else 0.0
            _point(w, LAYER_NOTCH, nt["xy"], nt["depth_mm"], width, nt["angle_deg"], nd)
        _line(w, LAYER_GRAIN, pg.grain[0], pg.grain[1], nd)
        # piece system text, one TEXT per key, stacked below the piece
        x0, y0 = float(pg.cut[:, 0].min()), float(pg.cut[:, 1].min()) - 10.0
        for i, (k, v) in enumerate(pg.text.items()):
            _text(w, LAYER_CUT, (x0, y0 - 8.0 * i), f"{k}: {v}", 5.0, nd)
        # placement (opaque) on layer 15 for round trips
        pl = pattern.panels[name].placement or {}
        if pl:
            _text(w, LAYER_TEXT, (x0, y0 - 8.0 * (len(pg.text) + 1)),
                  "placement: " + ",".join(_f(v, 3) for v in (pl.get("translation", []) + pl.get("rotation", []))), 4.0, nd)
        w.pair(0, "ENDBLK"); w.pair(8, "0")
        meta["pieces"][name] = {"n_cut": int(len(pg.cut)), "n_sew": int(len(pg.sew)), "n_notch": len(pg.notches),
                                "cut_self_intersections": len(pg.cut_self_intersections)}
    w.pair(0, "ENDSEC")
    # ---- ENTITIES
    w.pair(0, "SECTION"); w.pair(2, "ENTITIES")
    now = _dt.datetime.now()
    style = {"Style Name": prof.style_name, "Creation Date": now.strftime("%m/%d/%Y"), "Creation Time": now.strftime("%H:%M:%S"),
             "Author": prof.author, "Sample Size": prof.sample_size, "Grade Rule Table": "NONE",
             "Units": prof.units, "ASTM/D13 Proposal 1 Version": "1.0", "Curve Tolerance": _f(prof.curve_tol_mm, 2)}
    for i, (k, v) in enumerate(style.items()):
        _text(w, LAYER_CUT, (0.0, -8.0 * i), f"{k}: {v}", 5.0, nd)
    # lay pieces out in a row so a viewer shows them apart (INSERT offsets)
    x = 0.0
    for name, pg in pieces.items():
        lo, hi = pg.cut.min(axis=0), pg.cut.max(axis=0)
        w.pair(0, "INSERT"); w.pair(8, "0"); w.pair(2, name)
        w.pair(10, _f(x - lo[0], nd)); w.pair(20, _f(50.0 - lo[1], nd)); w.pair(30, "0.0")
        x += (hi[0] - lo[0]) + 50.0
    w.pair(0, "ENDSEC")
    w.pair(0, "EOF")
    Path(path).write_text(w.text())
    meta["path"] = str(path)
    return meta


# ----------------------------------------------------------------------------------------------
# Reader (round-trip / structural T3 checks)
# ----------------------------------------------------------------------------------------------
def _pairs(text: str):
    lines = text.splitlines()
    for i in range(0, len(lines) - 1, 2):
        try:
            code = int(lines[i].strip())
        except ValueError:
            continue
        yield code, lines[i + 1].strip()


def read_dxf(path: Union[str, Path]) -> Dict[str, Any]:
    """Parse an ASTM-style DXF into {'header':{}, 'blocks': {name: {'polylines': [(layer, closed, pts)],
    'lines': [(layer, a, b)], 'points': [(layer, xy, depth, width, angle)], 'texts': [(layer, xy, s)]}},
    'inserts': [(name, xy)], 'style_text': {k: v}}."""
    text = Path(path).read_text(errors="replace")
    it = iter(_pairs(text))
    out: Dict[str, Any] = {"header": {}, "blocks": {}, "inserts": [], "style_text": {}}
    section = None
    cur_block: Optional[str] = None
    entity: Optional[Dict[str, Any]] = None
    poly: Optional[Dict[str, Any]] = None

    def flush_entity():
        nonlocal entity, poly
        if entity is None:
            return
        tgt = out["blocks"].setdefault(cur_block, {"polylines": [], "lines": [], "points": [], "texts": []}) if cur_block else None
        t = entity.get("type")
        if t == "VERTEX" and poly is not None:
            poly["pts"].append((float(entity.get(10, 0)), float(entity.get(20, 0))))
        elif t == "SEQEND" and poly is not None:
            if tgt is not None:
                tgt["polylines"].append((poly["layer"], poly["closed"], np.asarray(poly["pts"])))
            poly = None
        elif t == "LINE" and tgt is not None:
            tgt["lines"].append((entity.get(8, "0"), (float(entity.get(10, 0)), float(entity.get(20, 0))),
                                 (float(entity.get(11, 0)), float(entity.get(21, 0)))))
        elif t == "POINT" and tgt is not None:
            tgt["points"].append((entity.get(8, "0"), (float(entity.get(10, 0)), float(entity.get(20, 0))),
                                  float(entity.get(30, 0)), float(entity.get(39, 0)), float(entity.get(50, 0))))
        elif t == "TEXT":
            s = entity.get(1, "")
            xy = (float(entity.get(10, 0)), float(entity.get(20, 0)))
            if tgt is not None:
                tgt["texts"].append((entity.get(8, "0"), xy, s))
            elif section == "ENTITIES" and ":" in s:
                k, v = s.split(":", 1)
                out["style_text"][k.strip()] = v.strip()
        elif t == "INSERT":
            out["inserts"].append((entity.get(2, ""), (float(entity.get(10, 0)), float(entity.get(20, 0)))))
        entity = None

    for code, val in it:
        if code == 0:
            flush_entity()
            if val == "SECTION":
                section = None
                entity = {"type": "SECTION"}
                continue
            if val == "ENDSEC":
                section = None
                continue
            if val == "BLOCK":
                entity = {"type": "BLOCK"}
                continue
            if val == "ENDBLK":
                cur_block = None
                continue
            if val == "POLYLINE":
                poly = {"layer": "0", "closed": False, "pts": []}
                entity = {"type": "POLYLINE"}
                continue
            entity = {"type": val}
            continue
        if entity is None:
            continue
        if entity["type"] == "SECTION" and code == 2:
            section = val
            entity = None
            continue
        if entity["type"] == "BLOCK" and code == 2:
            cur_block = val
            out["blocks"].setdefault(cur_block, {"polylines": [], "lines": [], "points": [], "texts": []})
            continue
        if entity["type"] == "POLYLINE" and poly is not None:
            if code == 8:
                poly["layer"] = val
            elif code == 70:
                poly["closed"] = bool(int(float(val)) & 1)
            continue
        entity[code] = val
    flush_entity()
    out["blocks"].pop(None, None)
    return out


def roundtrip_check(pattern: Pattern, path: Union[str, Path], prof: Optional[CompileProfile] = None,
                    tol_mm: float = 0.5) -> Dict[str, Any]:
    """Export, read back, and compare: piece count, per-piece sew polyline deviation, notch/grain presence."""
    prof = prof or CompileProfile()
    pieces = compile_pattern(pattern, prof)
    meta = write_dxf(pattern, path, prof, pieces)
    d = read_dxf(path)
    result: Dict[str, Any] = {"n_pieces_written": len(pieces), "n_blocks_read": len(d["blocks"]),
                              "n_inserts": len(d["inserts"]), "pieces": {}, "ok": True}
    for name, pg in pieces.items():
        blk = d["blocks"].get(name)
        if blk is None:
            result["pieces"][name] = {"ok": False, "reason": "block missing"}
            result["ok"] = False
            continue
        sew = [pts for (ly, closed, pts) in blk["polylines"] if ly == LAYER_SEW]
        cut = [pts for (ly, closed, pts) in blk["polylines"] if ly == LAYER_CUT]
        notches = [pt for pt in blk["points"] if pt[0] == LAYER_NOTCH]
        grains = [ln for ln in blk["lines"] if ln[0] == LAYER_GRAIN]
        dev = float(np.max(np.linalg.norm(sew[0] - pg.sew, axis=1))) if sew and len(sew[0]) == len(pg.sew) else float("inf")
        ok = dev <= tol_mm and len(cut) == 1 and len(notches) == len(pg.notches) and len(grains) == 1
        result["pieces"][name] = {"ok": ok, "sew_dev_mm": dev, "n_cut": len(cut), "n_notch_written": len(pg.notches),
                                  "n_notch_read": len(notches), "n_grain": len(grains)}
        result["ok"] = result["ok"] and ok
    result["units"] = d["style_text"].get("Units")
    result["export_meta"] = meta
    return result
