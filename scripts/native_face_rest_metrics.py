"""Audit impossible shared seam metrics against the flat material triangle on each side."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from prepare_recovered_drapes import record_json


def slack(lengths):
    low, middle, high = sorted(lengths)
    return float(low + middle - high)


def chart_metrics(mesh):
    """Only sewn triangles enter Warp's sewing-triangle rest construction."""
    bad = {}
    count = Counter()
    for name in mesh.panelNames:
        panel = mesh.panels[name]
        points = np.asarray(panel.panel_vertices)
        for face in np.asarray(panel.panel_faces):
            if not np.any(face < panel.n_stitches):
                continue
            ids = mesh._get_glob_ids(panel, face)
            if len(set(ids)) != 3:
                continue
            key = tuple(sorted(int(i) for i in ids))
            pairs = ((key[0], key[1]), (key[1], key[2]), (key[0], key[2]))
            shared = [float(mesh.orig_lens[k]) for k in pairs]
            count[name] += 1
            if slack(shared) > 0:
                continue
            flat = {int(g): points[i] for g, i in zip(ids, face)}
            local = [float(np.linalg.norm(flat[a] - flat[b])) for a, b in pairs]
            if key in bad:
                raise ValueError("Ambiguous face in welded topology")
            bad[key] = {
                "panel": name,
                "vertices": list(key),
                "shared": shared,
                "local": local,
                "shared_slack_mm": 10 * slack(shared),
                "local_slack_mm": 10 * slack(local),
            }
    return bad, count


def ordered_chart(local, sorted_ids, face):
    a, b, c = sorted_ids
    lengths = {(a, b): local[0], (b, c): local[1], (a, c): local[2]}
    i, j, k = face
    # Warp's helper places AB at length b, BC at a and CA at c.
    return [lengths[tuple(sorted(e))] for e in ((j, k), (i, j), (k, i))]


def project_triangle(values):
    """Closest length triple with a small positive triangle inequality margin."""
    v = np.array(values, dtype=float)
    if min(v) <= 0:
        raise ValueError("Nonpositive shared rest length")
    sign = np.ones(3)
    sign[np.argmax(v)] = -1
    margin = min(v) * 0.02
    return (v + max(0.0, margin - float(sign @ v)) * sign / 3).tolist()


@contextmanager
def use_material_metric(mesh, mode):
    from warp.sim import ModelBuilder

    bad, count = chart_metrics(mesh)
    report = {
        "policy": mode,
        "sewing_faces": sum(count.values()),
        "invalid": [bad[k] for k in sorted(bad)],
        "replaced": 0,
    }
    seen = set()
    original = ModelBuilder.create_triangle_with_edge_lengths

    def construct(builder, a, b, c, ids):
        key = tuple(sorted(int(i) for i in ids))
        if key in bad:
            rec = bad[key]
            if not np.allclose([a, b, c], rec["shared"], rtol=1e-8, atol=1e-10):
                raise ValueError("Warp rest lengths differ from mesher audit")
            if mode == "face_chart":
                vals = ordered_chart(rec["local"], key, ids)
            elif mode == "metric_projection":
                vals = ordered_chart(project_triangle([a, b, c]), key, ids)
            else:
                raise ValueError("Unknown rest metric")
            if slack(vals) <= 0:
                raise ValueError("Replacement triangle remains invalid")
            seen.add(key)
            return original(builder, *vals, ids)
        return original(builder, a, b, c, ids)

    with patch.object(ModelBuilder, "create_triangle_with_edge_lengths", construct):
        yield report
    if seen != set(bad):
        raise ValueError("Audited invalid faces did not match the cloth builder")
    report["replaced"] = len(seen)


def audit(a):
    from pygarment.meshgen.boxmeshgen import BoxMesh

    pf = json.loads((a.variants / "preflight.json").read_text())
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    a.out.mkdir(parents=True, exist_ok=True)
    result = {}
    import hashlib

    for gid, arms in list(pf.items())[: a.limit]:
        batch, body, sid = gid.split("__")
        fname = sid + "_specification.json"
        cache = {}
        rows = {}
        for arm, entry in arms.items():
            sig = entry["sha256"]
            if sig not in cache:
                path = (
                    a.dataset / batch / body / sid
                    if arm == "native"
                    else a.variants / sid / arm
                ) / fname
                if hashlib.sha256(path.read_bytes()).hexdigest() != sig:
                    raise ValueError("Unmatched native specification")
                if entry["mesh"]["success"]:
                    mesh = BoxMesh(str(path), res)
                    mesh.load()
                    bad, count = chart_metrics(mesh)
                    value = {
                        "sewing_faces": sum(count.values()),
                        "invalid": [bad[k] for k in sorted(bad)],
                    }
                else:
                    value = {"mesh_failure": entry["mesh"]}
                cache[sig] = value
            rows[arm] = {"sha256": sig, **cache[sig]}
        record_json(a.out / (sid + ".json"), rows)
        result[gid] = rows
    if len(result) == len(pf):
        record_json(a.out / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("variants", "dataset", "config", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--limit", type=int)
    audit(p.parse_args())
