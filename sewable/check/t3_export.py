"""T3 export: ASTM D6673 structural rules on the written DXF, round trip through `compile.read_dxf`,
independent audit through `check.audit.reparse_dxf`, and a hook for external CAD import outcomes.

Structural rules (docs/compile.md, docs/paper_notes/_landscape_manufacturing.md §A):
  dxf_parse, style_text (all Style System Text keys, Units METRIC|ENGLISH), piece_blocks (>= 1 block),
  cut_line (exactly one closed layer-1 boundary per block), piece_text (Piece Name present, <= 20 chars, other
  keys), grain_line (layer 7 present), layer_names (numeric ASTM layers only), nested_blocks (none),
  insert_count (one INSERT per block), cut_geometry (no self-intersection / duplicate points; vertex spacing),
  sew_inside_cut, notch_on_boundary, notch_depth (notch shallower than the allowance), precision (decimals),
  unit_extent.

CAD import outcomes (CLO3D, Style3D, VStitcher, AccuMark ...) cannot be produced here; pass them as
`cad_results = {"CLO3D": {"imported": True, "n_pieces": 3, "n_notches": 12, "grain_ok": True,
"sewing_length_ok": True, "message": "..."}, ...}` (see docs/check.md for the campaign protocol).
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..compile import geom
from .config import CheckConfig
from .report import Item, Report

L = "T3"
ASTM_LAYERS = {str(i) for i in range(1, 16)} | {"80", "81", "82", "83", "84", "85", "86", "87"}


def structural_items(d: Dict[str, Any], raw_text: str, cfg: CheckConfig) -> List[Item]:
    items: List[Item] = []
    st = d.get("style_text", {})
    miss = [k for k in cfg.required_style_keys if k not in st]
    items.append(Item(L, "style_text", "fail" if miss else "pass", {"missing": miss}, float(len(miss)), 0.0, "",
                      "Style System Text keys missing" if miss else ""))
    units = (st.get("Units") or "").upper()
    if units not in ("METRIC", "ENGLISH"):
        items.append(Item(L, "units", "fail", {"units": units}, message="Units must be METRIC or ENGLISH"))
    else:
        items.append(Item(L, "units", "pass", {"units": units}))
        nd = 2 if units == "METRIC" else 4
        decs = [len(m.group(1)) for m in re.finditer(r"\n\s*(?:10|20|11|21)\n-?\d+\.(\d+)", raw_text)]
        mx = max(decs) if decs else 0
        items.append(Item(L, "precision", "pass" if mx <= nd else "warn", {"units": units}, mx, nd, "decimals",
                          "" if mx <= nd else "coordinates carry more decimals than the unit convention"))
    blocks = d.get("blocks", {})
    items.append(Item(L, "piece_blocks", "pass" if blocks else "fail", {}, float(len(blocks)), 1.0, "",
                      "" if blocks else "no piece blocks"))
    # layers by number
    used = set()
    for b in list(blocks.values()) + [d.get("entities", {})]:
        for key in ("polylines", "lines", "points", "texts"):
            for e in b.get(key, []):
                used.add(e["layer"])
    bad = sorted(l for l in used if l not in ASTM_LAYERS)
    items.append(Item(L, "layer_names", "fail" if bad else "pass", {"bad": bad}, float(len(bad)), 0.0, "",
                      "geometry on non-ASTM layers (layers must be referenced by number)" if bad else ""))
    ins = [i["name"] for i in d.get("inserts", [])]
    for name, b in blocks.items():
        ids = {"block": name}
        cuts = [p for p in b["polylines"] if p["layer"] == "1"]
        closed = [p for p in cuts if p["closed"] or (len(p["pts"]) > 2 and np.linalg.norm(p["pts"][0] - p["pts"][-1]) < 1e-6)]
        if not cuts:
            items.append(Item(L, "cut_line", "fail", ids, 0.0, 1.0, "", "block has no layer-1 piece boundary"))
            continue
        if not closed:
            items.append(Item(L, "cut_line", "fail", ids, float(len(cuts)), 1.0, "", "layer-1 boundary is not closed"))
            continue
        items.append(Item(L, "cut_line", "pass" if len(cuts) == 1 else "warn", ids, float(len(cuts)), 1.0, "",
                          "" if len(cuts) == 1 else "more than one layer-1 polyline (internal cutouts belong on layer 11)"))
        cut = closed[0]["pts"]
        if np.linalg.norm(cut[0] - cut[-1]) < 1e-6:
            cut = cut[:-1]
        # geometry of the boundary
        seg = np.linalg.norm(np.diff(np.vstack([cut, cut[:1]]), axis=0), axis=1)
        # Keep the 0.01 mm threshold; avoid classifying its floating-point
        # representation (e.g. 0.009999999999999787) as a smaller segment.
        n_dup = int(np.sum(seg < 0.01 - 1e-9))
        xs = geom.self_intersections(cut, True)
        st_g = "fail" if (n_dup or xs) else "pass"
        items.append(Item(L, "cut_geometry", st_g, {**ids, "duplicates": n_dup, "self_intersections": len(xs)},
                          float(n_dup + len(xs)), 0.0, "", "" if st_g == "pass" else "duplicate points or self-intersecting boundary"))
        n_close = int(np.sum(seg < cfg.min_vertex_spacing_mm - 0.01))
        items.append(Item(L, "cut_spacing", "pass" if n_close == 0 else "warn", ids, float(n_close), 0.0, "",
                          "" if n_close == 0 else f"{n_close} boundary points closer than {cfg.min_vertex_spacing_mm} mm"))
        ext = cut.max(axis=0) - cut.min(axis=0)
        ok_ext = cfg.min_extent_mm <= max(ext) <= cfg.max_extent_mm
        items.append(Item(L, "unit_extent", "pass" if ok_ext else "fail", ids, float(max(ext)), cfg.max_extent_mm, "mm",
                          "" if ok_ext else "piece extent implausible (unit error?)"))
        # sew line inside cut
        sews = [p["pts"] for p in b["polylines"] if p["layer"] == "14"]
        if sews:
            sew = sews[0]
            inside = geom.point_in_polygon(sew, cut)
            near = geom.point_polyline_distance(sew[~inside], cut, True) <= 0.05 if (~inside).any() else np.array([], bool)
            n_out = int((~inside).sum() - near.sum())
            items.append(Item(L, "sew_inside_cut", "pass" if n_out == 0 else "fail", ids, float(n_out), 0.0, "",
                              "" if n_out == 0 else "sew line leaves the cut line"))
        else:
            items.append(Item(L, "sew_inside_cut", "warn", ids, message="no layer-14 sew line (allowance cannot be verified)"))
        # notches on the boundary, shallower than the allowance
        notches = [p for p in b["points"] if p["layer"] in ("4", "80", "81", "82", "83")]
        if notches:
            P = np.asarray([p["xy"] for p in notches])
            off = geom.point_polyline_distance(P, cut, True)
            worst = float(off.max())
            st_n = "pass" if worst <= cfg.notch_on_boundary_mm + 0.01 else ("warn" if worst <= cfg.notch_off_boundary_fail_mm else "fail")
            items.append(Item(L, "notch_on_boundary", st_n, {**ids, "n": len(notches)}, worst, cfg.notch_on_boundary_mm, "mm",
                              "" if st_n == "pass" else "notch points not on the layer-1 boundary"))
            if sews:
                allow = geom.point_polyline_distance(P, sews[0], True)
                depth = np.asarray([p["depth"] for p in notches])
                too_deep = int(np.sum(depth > allow + 0.01))
                items.append(Item(L, "notch_depth", "pass" if too_deep == 0 else "warn", {**ids, "n_too_deep": too_deep},
                                  float(too_deep), 0.0, "", "" if too_deep == 0 else "notch deeper than the local allowance (cuts into the garment)"))
        # grain
        grains = [ln for ln in b["lines"] if ln["layer"] == "7"]
        items.append(Item(L, "grain_line", "pass" if grains else "fail", ids, float(len(grains)), 1.0, "",
                          "" if grains else "no layer-7 grain line"))
        # piece text
        pt = d.get("piece_text", {}).get(name, {})
        if "Piece Name" not in pt:
            items.append(Item(L, "piece_text", "fail", ids, message="Piece Name missing"))
        else:
            miss = [k for k in cfg.required_piece_keys if k not in pt]
            longname = len(pt["Piece Name"]) > cfg.max_piece_name
            st_t = "warn" if (miss or longname) else "pass"
            items.append(Item(L, "piece_text", st_t, {**ids, "missing": miss, "name_len": len(pt["Piece Name"])},
                              float(len(miss)), 0.0, "", "" if st_t == "pass" else "piece text keys missing or name > 20 chars"))
        nested = b.get("inserts", [])
        items.append(Item(L, "nested_blocks", "fail" if nested else "pass", ids, float(len(nested)), 0.0, "",
                          "blocks must not be nested" if nested else ""))
        k = ins.count(name)
        items.append(Item(L, "insert_count", "pass" if k == 1 else "warn", ids, float(k), 1.0, "",
                          "" if k == 1 else "block should be inserted exactly once"))
    return items


def cad_items(cad_results: Optional[Dict[str, Dict[str, Any]]]) -> List[Item]:
    if not cad_results:
        return [Item(L, "cad_import", "skip", {}, message="external: run the CAD import campaign and pass cad_results")]
    items = []
    for tool, r in cad_results.items():
        ids = {"tool": tool, **{k: r[k] for k in ("n_pieces", "n_notches") if k in r}}
        ok = bool(r.get("imported", False))
        items.append(Item(L, "cad_import", "pass" if ok else "fail", ids, message=str(r.get("message", ""))))
        for key, check in (("grain_ok", "cad_grain"), ("notches_ok", "cad_notches"), ("sewing_length_ok", "cad_sewing_length")):
            if key in r:
                items.append(Item(L, check, "pass" if r[key] else "fail", {"tool": tool}, message=str(r.get(f"{key}_message", ""))))
    return items


def check_t3(pattern, rep: Report, cfg: CheckConfig, compiled=None, dxf_path: Optional[str] = None,
             cad_results: Optional[Dict[str, Any]] = None) -> None:
    from ..compile import read_dxf, write_dxf
    from ..compile.dxf import compare_compiled
    from .audit import reparse_dxf, compare_roundtrip
    if compiled is None and dxf_path is None:
        rep.add(L, "export", "skip", message="needs a CompiledPattern or a DXF path")
        rep.extend(cad_items(cad_results))
        return
    tmp = None
    if dxf_path is None:
        fd, tmp = tempfile.mkstemp(suffix=".dxf")
        os.close(fd)
        write_dxf(compiled, tmp)
        dxf_path = tmp
    try:
        try:
            raw = Path(dxf_path).read_text(encoding="latin-1")
            d = read_dxf(dxf_path)
        except Exception as ex:  # noqa: BLE001
            rep.add(L, "dxf_parse", "fail", {"path": str(dxf_path)}, message=f"cannot parse: {ex}")
            return
        rep.add(L, "dxf_parse", "pass", {"path": str(dxf_path) if tmp is None else "<temp>"})
        rep.extend(structural_items(d, raw, cfg))
        if compiled is not None:
            rep.extend(compare_compiled(compiled, d, cfg.roundtrip_tol_mm, level=L, prefix="roundtrip"))
        else:
            rep.add(L, "roundtrip", "skip", message="no CompiledPattern to compare against")
        if cfg.run_audit:
            try:
                rp = reparse_dxf(dxf_path)
                rep.extend(compare_roundtrip(pattern, compiled, rp, cfg.roundtrip_tol_mm))
            except Exception as ex:  # noqa: BLE001
                rep.add(L, "audit_parse", "fail", message=f"independent parser failed: {ex}")
        rep.extend(cad_items(cad_results))
    finally:
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass
