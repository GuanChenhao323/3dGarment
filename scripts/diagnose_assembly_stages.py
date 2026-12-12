"""Separate seam closure from gravity on the initially clean rank-4 reference."""

import argparse
import csv
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json

from sewable.core.pattern import Pattern
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import (
    XPBDConfig,
    build_constraints,
    seam_alignment,
    simulate,
)


def nonlocal_hits(faces, nodes, hits):
    """Exclude triangles touching at a vertex of the virtually sewn surface."""
    a, b = nodes[faces[hits]].transpose(1, 0, 2)
    return ~(a[:, :, None] == b[:, None, :]).any(axis=(1, 2))


def intersections(x, mesh, nodes):
    from igl.copyleft.cgal import remesh_self_intersections

    _, _, hit, _, _ = remesh_self_intersections(
        np.ascontiguousarray(x, dtype=float),
        np.ascontiguousarray(mesh.faces, dtype=np.int32),
        detect_only=True,
    )
    hit = np.asarray(hit, dtype=int).reshape(-1, 2)
    subset = hit[nonlocal_hits(mesh.faces, nodes, hit)]
    ids = mesh.vertex_panel[mesh.faces[subset, 0]]
    return len(hit), len(subset), int((ids[:, 0] == ids[:, 1]).sum())


def run(original, controls, out):
    config = read(original / "protocol.json")
    case = controls / "004_procedural_reference"
    baseline = read(case / "result.json")["xpbd"]
    assert read(controls / "protocol.json")["base"] == digest(
        original / "protocol.json"
    )
    assert digest(case / "pattern.npz") == baseline["sha256"]
    assert config["simulator"] == digest(Path("sewable/pipeline/xpbd_warp.py"))
    assert config["mesher"] == digest(Path("sewable/pipeline/mesh.py"))
    source = read(case / "source.json")
    if (source["rank"], source["arm"], source["body"]) != (
        4,
        "reference",
        "procedural",
    ):
        raise ValueError("Wrong case")
    p = Pattern.from_json(source["pattern"])
    mesh = mesh_pattern(p, config["mesh_mm"], use_triangle=True)
    mesh.x = place_metadata(mesh, p)
    with np.load(case / "pattern.npz") as a:
        for key, value in [
            ("rest", mesh.rest_2d),
            ("faces", mesh.faces),
            ("start", mesh.x),
        ]:
            np.testing.assert_array_equal(a[key], value)
        archived = {int(f): x for f, x in zip(a["frames"], a["history"])}
    body = procedural_body()
    arms = {
        "default": {},
        "weightless": {"gravity": [0.0, 0.0, 0.0]},
        "free": {
            "gravity": [0.0, 0.0, 0.0],
            "sew_compliance": 1.0e8,
            "sew_compliance_start": 1.0e8,
        },
    }
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "control": digest(controls / "protocol.json"),
            "source": digest(case / "source.json"),
            "xpbd": digest(Path("sewable/pipeline/xpbd.py")),
            "options": arms,
            "frames": 121,
        },
    )
    rows = []
    reference = {}
    for arm, changes in arms.items():
        cfg = XPBDConfig.from_dict(
            {**config["config"], **changes, "frame_cap": 121, "record_every": 1}
        )
        nodes = build_constraints(mesh, cfg).node

        def measure(f, x, info, arm=arm, nodes=nodes):
            if not np.isfinite(x).all():
                raise ValueError("Divergence")
            if arm == "default":
                if f in archived:
                    np.testing.assert_array_equal(x.astype(np.float32), archived[f])
                if 0 <= f < 40:
                    reference[f] = x.copy()
            elif arm == "weightless" and 0 <= f < 40:
                np.testing.assert_array_equal(x, reference[f])
            count, remote, same = intersections(x, mesh, nodes)
            dist = body.sdf(x)
            rows.append(
                {
                    "arm": arm,
                    "frame": f,
                    "hits": count,
                    "nonlocal_hits": remote,
                    "same_panel_nonlocal": same,
                    "inside": int((dist < 0).sum()),
                    "near": int((dist <= 5).sum()),
                    "gap_mm": float(np.mean(seam_alignment(x, mesh)[0])),
                    "peak_y_mm": float(np.max(x[:, 1])),
                    "mean_y_mm": float(np.mean(x[:, 1])),
                }
            )
            return False

        measure(-1, mesh.x, {})
        result = simulate(mesh, body, cfg, callback=measure)
        if (
            result.meta["stopped_by"] != "frame_cap"
            or len([x for x in rows if x["arm"] == arm]) != 122
        ):
            raise ValueError("Incomplete run")
        print(
            arm,
            "first distant pair",
            next(
                (x["frame"] for x in rows if x["arm"] == arm and x["nonlocal_hits"]),
                None,
            ),
            "last",
            rows[-1],
            flush=True,
        )
    with (out / "stages.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "controls", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
