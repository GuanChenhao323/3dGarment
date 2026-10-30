"""Independent DXF audit: a SECOND, minimal ASTM D6673 parser written separately from
`sewable.compile.read_dxf`, plus a comparison of what it reads against the source pattern.

Why: a writer and a reader written together can share a bug (wrong layer, swapped coordinates, lost notch) and
still round-trip perfectly. This parser shares no code with sewable.compile.dxf: it tokenises the file into
entity records first and interprets them afterwards, and it compares the sew line against the ORIGINAL
pattern curves (not the compiled polyline).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .report import Item

_NUM_RE = re.compile(r"^-?\d+\.(\d+)$")


def _records(path: Union[str, Path]) -> List[List[Tuple[int, str]]]:
    """Split the group-code stream into records, one per code-0 entry."""
    raw = Path(path).read_bytes().decode("latin-1").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    pairs: List[Tuple[int, str]] = []
    for k in range(0, len(raw) - 1, 2):
        c = raw[k].strip()
        if not c.lstrip("-").isdigit():
            raise ValueError(f"line {k + 1}: expected a group code, got {c!r}")
        pairs.append((int(c), raw[k + 1].strip()))
    recs: List[List[Tuple[int, str]]] = []
    for code, val in pairs:
        if code == 0:
            recs.append([(0, val)])
        elif recs:
            recs[-1].append((code, val))
    return recs


def _get(rec, code, default=None, cast=str):
    for c, v in rec:
        if c == code:
            try:
                return cast(v)
            except ValueError:
                return default
    return default


def reparse_dxf(path: Union[str, Path]) -> Dict[str, Any]:
    """Minimal independent parse: {'units', 'style', 'pieces': {block: {'cut': [pts], 'sew': [pts],
    'notches': [(x, y, depth, width, angle, layer)], 'grain': [(a, b)], 'mirror': [(a, b)], 'text': {k: v},
    'layers': [..], 'nested_inserts': [..]}}, 'inserts': [names], 'layers_used': [..], 'max_decimals': int}.
    Lengths in mm (ENGLISH files are scaled by 25.4)."""
    recs = _records(path)
    out: Dict[str, Any] = {"units": None, "style": {}, "pieces": {}, "inserts": [], "layers_used": [], "max_decimals": 0}
    layers_used = set()
    section = None
    block: Optional[str] = None
    open_poly: Optional[Dict[str, Any]] = None
    maxdec = 0
    for rec in recs:
        kind = rec[0][1]
        for c, v in rec[1:]:
            if c in (10, 20, 11, 21):
                m = _NUM_RE.match(v)
                if m:
                    maxdec = max(maxdec, len(m.group(1)))
        if kind == "SECTION":
            section = _get(rec, 2)
            continue
        if kind == "ENDSEC":
            section = None
            continue
        if section not in ("BLOCKS", "ENTITIES"):
            continue
        layer = _get(rec, 8, "0")
        if kind == "BLOCK":
            block = _get(rec, 2)
            out["pieces"][block] = {"cut": [], "sew": [], "other_polys": [], "notches": [], "grain": [], "mirror": [],
                                    "text": {}, "layers": [], "nested_inserts": [], "points": []}
            continue
        if kind == "ENDBLK":
            block = None
            continue
        if kind not in ("VERTEX", "SEQEND"):
            layers_used.add(layer)
        piece = out["pieces"].get(block) if block is not None else None
        if piece is not None and kind not in ("VERTEX", "SEQEND") and layer not in piece["layers"]:
            piece["layers"].append(layer)
        if kind == "POLYLINE":
            open_poly = {"layer": layer, "closed": bool(_get(rec, 70, 0, lambda s: int(float(s))) & 1), "pts": []}
            continue
        if kind == "VERTEX" and open_poly is not None:
            open_poly["pts"].append((_get(rec, 10, 0.0, float), _get(rec, 20, 0.0, float)))
            continue
        if kind == "SEQEND" and open_poly is not None:
            if piece is not None:
                _store_poly(piece, open_poly["layer"], open_poly["pts"])
            open_poly = None
            continue
        if kind == "LWPOLYLINE":
            xs = [float(v) for c, v in rec if c == 10]
            ys = [float(v) for c, v in rec if c == 20]
            if piece is not None:
                _store_poly(piece, layer, list(zip(xs, ys)))
            continue
        if kind == "LINE" and piece is not None:
            seg = ((_get(rec, 10, 0.0, float), _get(rec, 20, 0.0, float)), (_get(rec, 11, 0.0, float), _get(rec, 21, 0.0, float)))
            if layer == "7":
                piece["grain"].append(seg)
            elif layer == "6":
                piece["mirror"].append(seg)
            continue
        if kind == "POINT" and piece is not None:
            pt = (_get(rec, 10, 0.0, float), _get(rec, 20, 0.0, float), _get(rec, 30, 0.0, float),
                  _get(rec, 39, 0.0, float), _get(rec, 50, 0.0, float), layer)
            if layer in ("4", "80", "81", "82", "83"):
                piece["notches"].append(pt)
            else:
                piece["points"].append(pt)
            continue
        if kind == "TEXT":
            s = _get(rec, 1, "")
            if layer == "1" and ":" in s:
                k, v = s.split(":", 1)
                if piece is not None:
                    piece["text"][k.strip()] = v.strip()
                elif section == "ENTITIES":
                    out["style"][k.strip()] = v.strip()
            continue
        if kind == "INSERT":
            if piece is not None:
                piece["nested_inserts"].append(_get(rec, 2, ""))
            else:
                out["inserts"].append(_get(rec, 2, ""))
    out["layers_used"] = sorted(layers_used)
    out["max_decimals"] = maxdec
    out["units"] = (out["style"].get("Units") or "").upper() or None
    s = 25.4 if out["units"] == "ENGLISH" else 1.0
    for piece in out["pieces"].values():
        for key in ("cut", "sew", "other_polys"):
            piece[key] = [np.asarray(p, float).reshape(-1, 2) * s for p in piece[key]]
        piece["notches"] = [(x * s, y * s, d * s, w * s, a, ly) for (x, y, d, w, a, ly) in piece["notches"]]
        piece["grain"] = [((a[0] * s, a[1] * s), (b[0] * s, b[1] * s)) for a, b in piece["grain"]]
        piece["mirror"] = [((a[0] * s, a[1] * s), (b[0] * s, b[1] * s)) for a, b in piece["mirror"]]
    return out


def _store_poly(piece, layer, pts):
    if layer == "1":
        piece["cut"].append(pts)
    elif layer == "14":
        piece["sew"].append(pts)
    else:
        piece["other_polys"].append(pts)


# ------------------------------------------------------------------------------------------------
def _dist_to_polyline(P: np.ndarray, poly: np.ndarray) -> np.ndarray:
    A = poly
    B = np.roll(poly, -1, axis=0)
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    best = np.full(len(P), np.inf)
    for a, ab, l2 in zip(A, AB, L2):
        t = np.clip(((P - a) @ ab) / l2, 0.0, 1.0)
        d = np.hypot(*(P - (a + t[:, None] * ab)).T)
        best = np.minimum(best, d)
    return best


def compare_roundtrip(pattern, compiled, reparsed: Dict[str, Any], tol_mm: float = 0.5) -> List[Item]:
    """Audit items (level T3, checks `audit_*`): piece count, sew line vs the ORIGINAL panel curves within
    tol_mm, notch count and positions vs the compiled notches, grain line present."""
    items: List[Item] = []
    merged = getattr(compiled, "merged", {}) if compiled is not None else {}
    expected = [n for n in pattern.panels if n not in merged]
    blocks = reparsed["pieces"]
    st = "pass" if len(blocks) == len(expected) else "fail"
    items.append(Item("T3", "audit_piece_count", st, {"expected": len(expected), "read": len(blocks)},
                      len(blocks), len(expected), "", "" if st == "pass" else "piece count differs from the pattern"))
    for name in expected:
        bname = compiled.pieces[name].name if compiled is not None and name in compiled.pieces else name
        ids = {"panel": name, "block": bname}
        pc = blocks.get(bname)
        if pc is None:
            items.append(Item("T3", "audit_block", "fail", ids, message="no block for this panel"))
            continue
        ref = pattern.panels[name].outline(0.02)
        if not pc["sew"]:
            items.append(Item("T3", "audit_sewline", "fail", ids, None, tol_mm, "mm", "no layer-14 sew line"))
        else:
            sew = pc["sew"][0]
            dev = float(max(_dist_to_polyline(sew, ref).max(), _dist_to_polyline(ref, sew).max()))
            items.append(Item("T3", "audit_sewline", "pass" if dev <= tol_mm else "fail", ids, dev, tol_mm, "mm",
                              "" if dev <= tol_mm else "sew line deviates from the pattern curves"))
        exp_notches = compiled.pieces[name].notches if compiled is not None and name in compiled.pieces else None
        if exp_notches is not None:
            n_ok = len(pc["notches"]) == len(exp_notches)
            dev = 0.0
            if exp_notches and pc["notches"]:
                R = np.asarray([[x, y] for (x, y, *_r) in pc["notches"]])
                dev = float(max(np.min(np.hypot(*(R - n.xy[None]).T)) for n in exp_notches))
            on_cut = 0.0
            if pc["notches"] and pc["cut"]:
                R = np.asarray([[x, y] for (x, y, *_r) in pc["notches"]])
                on_cut = float(_dist_to_polyline(R, pc["cut"][0]).max())
            st = "pass" if n_ok and dev <= tol_mm and on_cut <= tol_mm else "fail"
            items.append(Item("T3", "audit_notches", st, {**ids, "expected": len(exp_notches), "read": len(pc["notches"]),
                                                          "off_cut_mm": round(on_cut, 3)}, dev, tol_mm, "mm",
                              "" if st == "pass" else "notch count/position differs or notch off the cut line"))
        st = "pass" if pc["grain"] else "fail"
        items.append(Item("T3", "audit_grain", st, ids, float(len(pc["grain"])), 1.0, "", "" if pc["grain"] else "no grain line"))
    return items
