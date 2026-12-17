"""Evaluate hem-bridge inseam identification on the rejected generated layout."""

import argparse
import csv
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from complete_leg_routing import replay
from direct_gather_mode import finish
from draw_port_stream import checked
from igl.copyleft.cgal import intersect_other
from predict_stitch_program import digest, read, record_json
from route_inseams import guides, hems
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from trace_gain_assembly import ARMS, prepare
from waist_clearance import Fixture, readout, simulate

from sewable.pipeline.body import load_obj_body
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def bridge_guide(mesh):
    sides = {}
    for side, (v, k) in hems(mesh).items():
        candidates = []
        for pos in [0, k]:
            pair = sorted((v[pos - 1], v[pos]))
            dist = abs(float(mesh.x[pair, 0].mean()))
            candidates.append((dist, pair))
        (inner, pair), (outer, _) = sorted(candidates)
        if outer - inner < 1e-6:
            raise ValueError("Tied endpoints")
        joins = [
            p for p in mesh.seam_pairs if np.any((np.sort(p, axis=1) == pair).all(1))
        ]
        if len(joins) != 1:
            raise ValueError("Ambiguous inseam")
        sides[side] = np.unique(joins[0])
    ids = np.union1d(*sides.values())
    return ids, 0.008 * (np.isin(ids, sides[1]).astype(int) - np.isin(ids, sides[-1]))


class BridgeFixture(Fixture):
    def __init__(self, m, ids):
        self.ids, self.target = bridge_guide(m)
        self.waist = ids
        self.level = m.x[ids, 1] * 0.001


def waist_ids(m):
    sewn = {k for a, b, _ in m.stitch_refs for k in [a, b]}
    return np.unique(
        np.concatenate(
            [
                v
                for k, v in m.edge_vertices.items()
                if k not in sewn and m.x[v, 1].mean() > 700
            ]
        )
    )


def cloth_contact(x, faces, body):
    pairs = intersect_other(
        np.ascontiguousarray(x, dtype=float),
        np.asarray(faces, dtype=np.int64),
        body.vertices,
        np.asarray(body.faces, dtype=np.int64),
        detect_only=True,
    )[0]
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("Unexpected CGAL response")
    return len(pairs)


def run(
    paired,
    refs,
    vec,
    common,
    base,
    grade,
    assembly,
    controls,
    route,
    study,
    avatar,
    out,
    first,
):
    meta, af = inputs(assembly, "all", "trace_gain_assembly")
    prev, rf = inputs(controls, "all", "check_gain_assembly")
    pm, _ = inputs(route, "all", "route_inseams")
    sm, sf = inputs(study, "all", "waist_clearance")
    roots = (vec, common, base, grade)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or prev["refs"] != digest(refs)
        or sm["route"] != digest(route / "all/done.json")
        or pm["controls"] != digest(controls / "all/done.json")
        or prev["assembly"] != digest(assembly / "all/done.json")
        or sm["avatar"] != digest(avatar)
        or meta["inputs"] != [digest(p / "all/done.json") for p in roots]
        or read(vec / "protocol.json")["paired"] != digest(paired / "paired.json")
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for k, v in meta["modules"].items()
        )
    ):
        raise ValueError("Source mismatch")
    locks = [
        inputs(p, "all", n)[1]
        for p, n in zip(
            roots,
            (
                "draw_panel_vectors",
                "project_common_start",
                "grade_panel_vectors",
                "grade_action_lookup",
            ),
            strict=True,
        )
    ]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "study": digest(study / "all/done.json"),
            "helpers": signature(
                (
                    "waist_clearance",
                    "complete_leg_routing",
                    "trace_gain_assembly",
                    "route_inseams",
                )
            ),
        },
    )
    with (study / "all/waist_support.csv").open() as f:
        audit = {
            int(r["frame"]): r
            for r in csv.DictReader(f)
            if r["fixture"] == "1" and r["body"] == "mean" and r["subset"] == "layout_2"
        }
    if audit[239]["clean"] != "1":
        raise ValueError("No eligible layout")
    cfg = XPBDConfig.from_dict(meta["cfg"])
    val = cohort(paired, refs)
    cases = {}
    n = 0
    for idx, i in enumerate(meta["indices"], 1):
        label = f"layout_{idx}"
        p, _ = reference(val[i - 1])
        prep, _ = prepare(
            *(checked(p, h, i) for p, h in zip(roots, locks, strict=True))
        )
        for method in ("reference", *ARMS):
            m = (
                replay(p, controls, label, rf)[0]
                if method == "reference"
                else replay(prep[method][0], assembly, label + "/" + method, af)[0]
            )
            prediction = bridge_guide(m)
            if idx != 2 or method == "reference":
                for a, b in zip(prediction, guides(m), strict=True):
                    np.testing.assert_array_equal(a, b)
                n += 1
            else:
                try:
                    guides(m)
                except ValueError as exc:
                    if str(exc) != "Expected two inseams":
                        raise
                else:
                    raise ValueError("Wrong rejection set")
            if idx == 2:
                cases[method] = m
    if n != 9:
        raise ValueError("Unexpected agreement count")
    print("matched", n, flush=True)
    body = load_obj_body(avatar, units="auto")
    files = {}
    rows = []
    for method, m in cases.items():
        if first and method not in ["reference", "post"]:
            continue
        ids = waist_ids(m)
        rings = hems(m)
        cs = build_constraints(m, cfg)
        if method == "reference":
            path = study / "layout_2_mean_1.npz"
            for file in (path, path.with_suffix(".json")):
                if digest(file) != sf[file.name]:
                    raise ValueError("Reference changed")
            static = read(path.with_suffix(".json"))["converged"]
        else:
            path = out / (method + ".npz")
            static = simulate(path, m, body, cfg, BridgeFixture(m, ids))
            for file in (path, path.with_suffix(".json")):
                files[file.name] = digest(file)
        with np.load(path, allow_pickle=False) as h:
            hist = h["history"]
            frames = list(h["frames"])
            np.testing.assert_array_equal(
                h["final"].astype(hist.dtype), hist[frames.index(239)]
            )
            for f in (40, 60, 239):
                x = h["final"] if f == 239 else hist[frames.index(f)].astype(float)
                result = readout(x, body, m, cs, rings, ids, static and f == 239)
                if method == "reference" and any(
                    int(audit[f][k]) != v for k, v in result.items()
                ):
                    raise ValueError("Reference mismatch")
                pairs = cloth_contact(x, m.faces, body)
                delta = (
                    round(
                        1000 * np.linalg.norm(x - hist[frames.index(230)], axis=1).max()
                    )
                    if f == 239
                    else None
                )
                rows.append(
                    {
                        "method": method,
                        "frame": f,
                        **result,
                        "contact": pairs,
                        "strong": int(result["clean"] and pairs == 0),
                        "last_motion_um": delta if f == 239 else -1,
                    }
                )
        print(rows[-1], flush=True)
    finish(out, "first" if first else "all", files, {"hem_transfer.csv": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "vec",
        "common",
        "base",
        "grade",
        "assembly",
        "controls",
        "route",
        "study",
        "avatar",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
