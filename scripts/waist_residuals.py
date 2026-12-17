"""Locate residual collisions and extension after supporting the waistband."""

import argparse
import csv
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from complete_leg_routing import replay
from diagnose_assembly_stages import nonlocal_hits
from direct_gather_mode import finish
from igl.copyleft.cgal import remesh_self_intersections
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from waist_clearance import waist

from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def classify(m, cs, ids, x):
    ring = np.isin(cs.node, cs.node[ids])
    top = m.x[:, 1] >= 960
    _, _, hits, _, _ = remesh_self_intersections(
        np.ascontiguousarray(x, dtype=float),
        np.ascontiguousarray(m.faces, dtype=np.int32),
        detect_only=True,
    )
    hits = np.asarray(hits, int).reshape(-1, 2)
    hits = hits[nonlocal_hits(m.faces, cs.node, hits)]
    tri = m.faces[hits]
    near = ring[tri].any(axis=(1, 2))
    high = top[tri].any(axis=(1, 2))
    same = m.vertex_panel[tri[:, 0, 0]] == m.vertex_panel[tri[:, 1, 0]]
    gaps = np.linalg.norm(x[cs.sew_idx[:, 0]] - x[cs.sew_idx[:, 1]], axis=1)
    over = gaps > 3
    loc = ring[cs.sew_idx].any(axis=1)
    a, b = m.edges().T
    rest = np.linalg.norm(m.rest_2d[a] - m.rest_2d[b], axis=1)
    actual = np.linalg.norm(x[a] - x[b], axis=1)
    sewn = {k for a0, b0, _ in m.stitch_refs for k in [a0, b0]}
    paths = [
        v for k, v in m.edge_vertices.items() if k not in sewn and np.isin(v, ids).all()
    ]
    perimeter = sum(np.linalg.norm(np.diff(x[p], axis=0), axis=1).sum() for p in paths)
    strain = actual / rest - 1
    return {
        "remote": len(hits),
        "same_panel": int(same.sum()),
        "touch_waist": int(near.sum()),
        "below_band": int((~high).sum()),
        "gap_um": round(1000 * gaps.max()),
        "bad_pairs": int(over.sum()),
        "bad_on_waist": int((over & loc).sum()),
        "bad_below_band": int((over & ~top[cs.sew_idx].any(axis=1)).sum()),
        "waist_um": round(1000 * perimeter),
        "extension95_ppm": round(1e6 * np.percentile(strain, 95)),
        "compression05_ppm": round(1e6 * np.percentile(strain, 5)),
    }


def run(paired, refs, vec, assembly, controls, route, study, out, first):
    meta, _ = inputs(assembly, "all", "trace_gain_assembly")
    prev, rf = inputs(controls, "all", "check_gain_assembly")
    pm, _ = inputs(route, "all", "route_inseams")
    sm, sf = inputs(study, "all", "waist_clearance")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or prev["refs"] != digest(refs)
        or sm["route"] != digest(route / "all/done.json")
        or pm["controls"] != digest(controls / "all/done.json")
        or prev["assembly"] != digest(assembly / "all/done.json")
        or meta["inputs"][0] != digest(vec / "all/done.json")
        or read(vec / "protocol.json")["paired"] != digest(paired / "paired.json")
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for k, v in meta["modules"].items()
        )
    ):
        raise ValueError("Source mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "study": digest(study / "all/done.json"),
            "helpers": signature(
                ("waist_clearance", "complete_leg_routing", "diagnose_assembly_stages")
            ),
        },
    )
    with (study / "all/waist_support.csv").open() as f:
        audit = {
            (r["subset"], r["body"], int(r["frame"])): r
            for r in csv.DictReader(f)
            if r["fixture"] == "1"
        }
    val = cohort(paired, refs)
    rows = []
    for idx, i in enumerate(meta["indices"][: 1 if first else 2], 1):
        label = f"layout_{idx}"
        p, _ = reference(val[i - 1])
        mesh, _, _ = replay(p, controls, label, rf)
        cs = build_constraints(mesh, XPBDConfig.from_dict(meta["cfg"]))
        ids, _, _ = waist(mesh)
        for key in ["capsule", "mean"]:
            path = study / f"{label}_{key}_1.npz"
            if digest(path) != sf[path.name]:
                raise ValueError("Changed trial")
            with np.load(path, allow_pickle=False) as h:
                for frame in (40, 60, 239):
                    x = (
                        h["final"]
                        if frame == 239
                        else h["history"][list(h["frames"]).index(frame)].astype(float)
                    )
                    counts = classify(mesh, cs, ids, x)
                    old = audit[label, key, frame]
                    if not all(int(old[k]) == counts[k] for k in ("remote", "gap_um")):
                        raise ValueError("Replay mismatch")
                    rows.append(
                        {"subset": label, "body": key, "frame": frame, **counts}
                    )
    finish(out, "first" if first else "all", {}, {"waist_residuals.csv": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "vec",
        "assembly",
        "controls",
        "route",
        "study",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
