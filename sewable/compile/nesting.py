"""Marker-making DIAGNOSTIC: bottom-left strip packing of the compiled cut pieces.

This is not a production nester. It answers "roughly how much fabric does this pattern need and does every
piece fit across the roll" so T4 can report marker utilisation. Rules honoured:
  * the roll runs along +x, fabric width along y; a piece's grain line is laid parallel to x;
  * rotations restricted to `allow_rotations` (0/180 for two-way fabric, 0 for one-way/nap);
  * mirrored left/right pieces are already explicit pieces in the compiled pattern and are never flipped;
  * `gap_mm` buffer between pieces (cutter spacing).
Algorithm: rasterise each piece (resolution `res_mm`, dilated by the gap plus one pixel so raster placements
never overlap in exact geometry), place largest first at the lowest-x then lowest-y free position found by FFT
correlation of the occupancy grid. Utilisation = sum of exact cut-polygon areas / (fabric width x used length).

If the `sparrow` CLI (Gardeyn et al., arXiv 2509.13329) is on PATH and `engine` is 'auto' or 'sparrow', the
instance is written in sparrow's JSON strip-packing format and solved by it; any failure falls back to the
raster packer (`result['engine']` says which ran). The sparrow I/O format is an assumption to verify against
the installed version (docs/compile.md).
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, signal

from . import geom


def _rot(theta_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def _grain_aligned(piece) -> Tuple[np.ndarray, float]:
    """Cut polygon rotated so that the grain line points along +x. Returns (poly, base angle deg)."""
    g = piece.grain.value
    d = g[1] - g[0]
    ang = math.degrees(math.atan2(d[1], d[0]))
    poly = piece.cutline.value @ _rot(-ang).T
    return poly, -ang


def _rasterise(poly: np.ndarray, res: float, pad_px: int) -> Tuple[np.ndarray, np.ndarray]:
    lo = poly.min(axis=0)
    hi = poly.max(axis=0)
    nx = int(math.ceil((hi[0] - lo[0]) / res)) + 1
    ny = int(math.ceil((hi[1] - lo[1]) / res)) + 1
    xs = lo[0] + (np.arange(nx) + 0.5) * res
    ys = lo[1] + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    inside = geom.point_in_polygon(np.column_stack([X.ravel(), Y.ravel()]), poly).reshape(ny, nx)
    # boundary pixels: any pixel within res of the outline
    dist = geom.point_polyline_distance(np.column_stack([X.ravel(), Y.ravel()]), poly, True).reshape(ny, nx)
    mask = inside | (dist <= res * 0.75)
    if pad_px > 0:
        mask = np.pad(mask, pad_px)
        mask = ndimage.binary_dilation(mask, iterations=pad_px)
    origin = lo - pad_px * res  # world coords of pixel (0,0) lower-left corner
    return mask, origin


def _raster_pack(items, width: float, res: float, gap: float, allow_rotations) -> Dict[str, Any]:
    H = int(math.floor(width / res))
    pad = int(math.ceil(gap / res)) + 1
    total_len_px = int(sum(max(m.shape) for it in items for m in [it["masks"][0][0]]) + 10)
    grid = np.zeros((H, max(total_len_px, 10)), bool)
    placements, used_x = [], 0.0
    unplaced = []
    for it in items:
        best = None
        for (mask, origin, rot) in it["masks"]:
            h, w = mask.shape
            if h > H:
                continue
            if w > grid.shape[1]:
                grid = np.pad(grid, ((0, 0), (0, w + 10)))
            cnt = signal.fftconvolve(grid.astype(float), mask[::-1, ::-1].astype(float), mode="valid")
            free = np.argwhere(cnt < 0.5)  # (row y, col x)
            if free.size == 0:
                grid = np.pad(grid, ((0, 0), (0, w + 10)))
                cnt = signal.fftconvolve(grid.astype(float), mask[::-1, ::-1].astype(float), mode="valid")
                free = np.argwhere(cnt < 0.5)
            order = np.lexsort((free[:, 0], free[:, 1]))
            y, x = free[order[0]]
            score = (x + w, y)
            if best is None or score < best[0]:
                best = (score, x, y, mask, origin, rot)
        if best is None:
            unplaced.append(it["name"])
            continue
        _, x, y, mask, origin, rot = best
        h, w = mask.shape
        grid[y:y + h, x:x + w] |= mask
        # world placement: translate so pixel (0,0) of the mask lands at (x*res, y*res)
        shift = np.array([x * res, y * res]) - origin
        poly = it["polys"][rot] + shift
        used_x = max(used_x, float(poly[:, 0].max()))
        placements.append({"piece": it["name"], "copy": it["copy"], "rotation_deg": rot,
                           "base_rotation_deg": it["base"], "offset": shift.tolist(),
                           "bbox": [poly.min(axis=0).tolist(), poly.max(axis=0).tolist()]})
    return {"placements": placements, "length_mm": used_x, "unplaced": unplaced}


def _sparrow(items, width: float, gap: float, allow_rotations, timeout_s: int) -> Optional[Dict[str, Any]]:
    exe = shutil.which("sparrow")
    if exe is None:
        return None
    inst = {"name": "sewable", "strip_height": width,
            "items": [{"id": i, "demand": 1, "allowed_orientations": [float(r) for r in allow_rotations],
                       "shape": {"type": "simple_polygon", "data": it["polys"][0].tolist()}} for i, it in enumerate(items)]}
    with tempfile.TemporaryDirectory() as td:
        ip = Path(td) / "sewable.json"
        ip.write_text(json.dumps(inst))
        try:
            subprocess.run([exe, "-i", str(ip), "-t", str(timeout_s)], cwd=td, check=True, capture_output=True,
                           timeout=timeout_s + 30)
        except (subprocess.SubprocessError, OSError):
            return None
        sols = sorted(Path(td).rglob("final*.json")) or sorted(Path(td).rglob("sol*.json"))
        if not sols:
            return None
        try:
            sol = json.loads(sols[-1].read_text())
            length = float(sol.get("solution", sol).get("strip_width", sol.get("strip_width")))
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
    return {"placements": [], "length_mm": length, "unplaced": [], "raw": "sparrow"}


def nest_strip(compiled, fabric_width_mm: float, allow_rotations: Sequence[int] = (0, 180), gap_mm: float = 3.0,
               res_mm: float = 5.0, engine: str = "auto", timeout_s: int = 30) -> Dict[str, Any]:
    """Strip-pack the compiled pieces on a roll of width `fabric_width_mm`. Returns
    {'utilisation', 'length_mm', 'fabric_width_mm', 'placements', 'unplaced', 'engine', 'piece_area_mm2'}."""
    allow_rotations = tuple(int(r) for r in allow_rotations if int(r) in (0, 180)) or (0,)
    pad = int(math.ceil(gap_mm / res_mm)) + 1
    items: List[Dict[str, Any]] = []
    area = 0.0
    for name, pc in compiled.pieces.items():
        base_poly, base = _grain_aligned(pc)
        qty = 1
        try:
            qty = max(1, int(pc.text["Quantity"].value))
        except (KeyError, ValueError, AttributeError):
            pass
        polys = {r: base_poly @ _rot(r).T for r in allow_rotations}
        for c in range(qty):
            masks = []
            for r, poly in polys.items():
                m, origin = _rasterise(poly, res_mm, pad)
                masks.append((m, origin, r))
            items.append({"name": name, "copy": c, "base": base, "polys": polys, "masks": masks,
                          "area": abs(geom.signed_area(base_poly))})
            area += abs(geom.signed_area(base_poly))
    items.sort(key=lambda it: -it["area"])
    res = None
    eng = "raster-bl"
    if engine in ("auto", "sparrow"):
        res = _sparrow(items, fabric_width_mm, gap_mm, allow_rotations, timeout_s)
        if res is not None:
            eng = "sparrow"
    if res is None:
        res = _raster_pack(items, fabric_width_mm, res_mm, gap_mm, allow_rotations)
    placed_area = sum(it["area"] for it in items if it["name"] not in res["unplaced"])
    L = res["length_mm"]
    util = placed_area / (fabric_width_mm * L) if L > 0 else 0.0
    return {"utilisation": float(min(util, 1.0)), "length_mm": float(L), "fabric_width_mm": float(fabric_width_mm),
            "placements": res["placements"], "unplaced": res["unplaced"], "engine": eng,
            "piece_area_mm2": float(area), "allow_rotations": list(allow_rotations), "gap_mm": gap_mm, "res_mm": res_mm}
