"""Reinsert evaluated 2D edges into a native garment while preserving its sewing metadata."""

import argparse
from copy import deepcopy
from itertools import islice
import json
from pathlib import Path

import numpy as np

from compare_visible_repairs import pair, substituted_target
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve


class NonrepresentableBezier(ValueError):
    """Relative control coordinates cannot describe this absolute curve."""


def encode_curvature(edge, unit, original=None):
    if edge.kind == "line":
        return None
    if edge.kind == "arc":
        right = (edge.center_side == "right") == bool(edge.large_arc)
        return {"type": "circle", "params": [float(edge.radius / unit), bool(edge.large_arc), right]}
    if edge.kind not in ("quadratic", "cubic"):
        raise ValueError(f"Unsupported edge kind {edge.kind}")
    delta = edge.pts[-1] - edge.pts[0]
    denom = np.dot(delta, delta)
    if denom == 0:
        if any(not np.array_equal(pt, edge.start) for pt in edge.pts[1:-1]):
            raise NonrepresentableBezier("A zero chord cannot encode a displaced relative control point")
        # Every finite relative control maps to this single point. Keep the author's parameters.
        if isinstance(original, (list, tuple)) and edge.kind == "quadratic":
            return original
        if isinstance(original, dict) and original.get("type", "quadratic") == edge.kind:
            return original
        return {"type": edge.kind, "params": [[0., 0.] for _ in edge.pts[1:-1]]}
    perpendicular = np.array([-delta[1], delta[0]])
    params = []
    for point in edge.pts[1:-1]:
        offset = point - edge.pts[0]
        params.append([float(np.dot(offset, delta) / denom), float(np.dot(offset, perpendicular) / denom)])
    return {"type": edge.kind, "params": params}


def native_edges(spec, pattern):
    native = load_garmentcode(spec)
    if set(native.panels) != set(pattern.panels):
        raise ValueError("Encoded and native panel names differ")
    original_pairs = {pair(s.a, s.b) for s in native.stitches}
    pairs = {pair(s.a, s.b) for s in pattern.stitches}
    if pairs != original_pairs or len(native.stitches) != len(pattern.stitches):
        raise ValueError("Encoded and native stitch pairings differ")
    if spec["properties"]["curvature_coords"] != "relative":
        raise ValueError("This native serializer requires relative curvature coordinates")
    result = deepcopy(spec)
    unit = 1000.0 / spec["properties"]["units_in_meter"]
    for name, panel in pattern.panels.items():
        dest = result["pattern"]["panels"][name]
        if len(dest["edges"]) != len(panel.edges):
            raise ValueError(f"Edge count differs on {name}")
        flipped = native.panels[name].meta.get("reversed", False)
        verts = {}
        for i, row in enumerate(dest["edges"]):
            edge = panel.edges[-i - 1].reversed() if flipped else panel.edges[i]
            for idx, pos in zip(row["endpoints"], (edge.pts[0], edge.pts[-1])):
                if idx in verts and not np.allclose(verts[idx], pos, atol=1e-8, rtol=0):
                    raise ValueError(f"Endpoint mismatch at {name}/{idx}")
                verts[idx] = pos
            curvature = encode_curvature(edge, unit, row.get("curvature"))
            if curvature is None:
                row.pop("curvature", None)
            else:
                row["curvature"] = curvature
        if set(verts) != set(range(len(dest["vertices"]))):
            raise ValueError(f"Unmapped vertex at {name}")
        dest["vertices"] = [(verts[k] / unit).tolist() for k in range(len(verts))]
    decoded = load_garmentcode(result)
    max_error = 0.0
    for name, panel in pattern.panels.items():
        for before, after in zip(panel.edges, decoded.panels[name].edges, strict=True):
            if before.kind != after.kind:
                raise ValueError(f"Curve class changed on {name}")
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                max_error = max(max_error, float(np.linalg.norm(before.point(t) - after.point(t))))
    if max_error > 1e-5:
        raise ValueError(f"Native curve round-trip discrepancy {max_error} mm")
    return result, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("records", "native", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--id", required=True)
    parser.add_argument("--predictions", type=Path, help="Omit to export the input geometry without solving")
    args = parser.parse_args()
    with args.records.open() as f:
        record = next(r for r in map(json.loads, islice(f, 500)) if r["id"] == args.id)
    geometry = record["geometry_text"]
    source = record["messages"][-1]["content"][0]["text"]
    pattern, _, issues = text_to_pattern(source, geometry_text=geometry)
    if schema_violations(issues):
        raise ValueError(issues)
    meta = {"id": args.id, "applied": False, "mode": "raw"}
    if args.predictions:
        with args.predictions.open() as f:
            raw = next(r for r in map(json.loads, f) if r["id"] == args.id)
        try:
            target = substituted_target(json.loads(source), json.loads(geometry)["stitches"], raw["text"])
            _, graph, issues = text_to_pattern(json.dumps(target), geometry_text=geometry)
            if schema_violations(issues):
                raise ValueError(issues)
            solved = solve(pattern.copy(), graph, SolverConfig(max_move_mm=5.0, move_budget="fail"))
            meta.update(mode="solver", reason=solved.reason, applied=bool(accepted(solved)))
            if meta["applied"]:
                pattern = solved.pattern
        except (KeyError, TypeError, IndexError, ValueError, ArithmeticError, RuntimeError) as exc:
            meta.update(mode="solver", reason=str(exc))
    spec, max_error = native_edges(json.loads(args.native.read_text()), pattern)
    with args.out.open("x") as f:
        json.dump(spec, f)
    print(json.dumps(dict(meta, roundtrip_max_mm=max_error)))


if __name__ == "__main__":
    main()
