"""Restore simple cut outlines near short segments without a clean counterpart."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from prepare_recovered_drapes import record_json
from probe_collapsed_seams import native_mesh
from sewable.compile.geom import self_intersections, vertex_touches
from sewable.core.pattern import load_garmentcode


def move_vertex(props, name, panel):
    def load(p):
        spec = {"properties": props, "pattern": {"panels": {name: p}, "stitches": []}}
        return load_garmentcode(spec, derive_flip=False).panels[name]

    base = load(panel)
    outline = base.outline(0.05)
    xs = self_intersections(outline)
    if not xs:
        return panel, None
    scale = 1000.0 / props.get("units_in_meter", 100)
    vertices = np.asarray(panel["vertices"], dtype=float) * scale
    indices = {
        i
        for e in panel["edges"]
        for i in e["endpoints"]
        if np.linalg.norm(vertices[e["endpoints"][0]] - vertices[e["endpoints"][1]])
        <= 5
    }
    close = sorted(
        i
        for i in indices
        if min(np.linalg.norm(vertices[i] - pt) for _, _, pt in xs) <= 10
    )
    earlier = np.array([e.length() for e in base.edges])
    for radius in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        best = None
        for i in close:
            for k in range(16):
                angle = 2 * np.pi * k / 16
                delta = radius * np.array([np.cos(angle), np.sin(angle)])
                candidate = copy.deepcopy(panel)
                candidate["vertices"][i] = ((vertices[i] + delta) / scale).tolist()
                q = load(candidate)
                if q.meta.get("reversed") != base.meta.get("reversed"):
                    continue
                if any(
                    np.linalg.norm(q.vertices[a] - q.vertices[b]) < 0.5
                    for a, b in q.endpoints
                ):
                    continue
                curve = q.outline(0.05)
                if self_intersections(curve) or vertex_touches(curve):
                    continue
                changes = np.array([e.length() for e in q.edges]) - earlier
                score = (float(np.abs(changes).max()), float(changes @ changes), i, k)
                if best is None or score < best[0]:
                    best = (
                        score,
                        candidate,
                        {
                            "vertex": i,
                            "step_mm": radius,
                            "delta_mm": delta.tolist(),
                            "max_edge_length_change_mm": score[0],
                            "crossings_before": len(xs),
                            "crossings_after": 0,
                        },
                    )
        if best:
            return best[1], best[2]
    return panel, {"crossings_before": len(xs), "unresolved": True}


def repair(spec):
    revised = copy.deepcopy(spec)
    actions = {}
    for n, p in spec["pattern"]["panels"].items():
        panel, info = move_vertex(spec.get("properties", {}), n, p)
        revised["pattern"]["panels"][n] = panel
        if info is not None:
            actions[n] = info
    return revised, actions


def run(a):
    pre = json.loads(a.preflight.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "preflight": digest(a.preflight),
            "config": digest(a.config),
            "arms": ["pristine", "raw", "target_mixture_model"],
            "scope": "retrospective on the four native pilot designs",
            "mesh_guided_selection": False,
        },
    )
    rows = {}
    for gid, arms in pre.items():
        sid = gid.split("__")[-1]
        rows[sid] = {}
        for arm in ("pristine", "raw", "target_mixture_model"):
            path = a.variants / sid / arm / (sid + "_specification.json")
            if digest(path) != arms[arm]["sha256"]:
                raise ValueError("Unmatched native export")
            spec = json.loads(path.read_text())
            q, actions = repair(spec)
            changed = q != spec
            base = arms[arm]["mesh"]
            m = base
            if changed:
                output = a.out / sid / arm
                output.mkdir(parents=True, exist_ok=True)
                dest = output / path.name
                record_json(dest, q)
                m = native_mesh(dest, res)
            rows[sid][arm] = {
                "changed": changed,
                "panels": actions,
                "base": base,
                "result": m,
            }
    record_json(a.out / "summary.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("preflight", "variants", "config", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    run(p.parse_args())
