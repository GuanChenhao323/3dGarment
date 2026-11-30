"""Register a body-clearance predictor before measuring the draped effects of width errors."""

import argparse
from pathlib import Path

import igl
import numpy as np
import yaml
from scipy.spatial import ConvexHull

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from sewable.core.pattern import load_garmentcode, panel_point_3d
from test_selective_skirt_measurement import choose_lower
from test_skirt_boundary_evidence import change_width, interfaces, open_length


def lower_body_edges(body, labels):
    vertices, faces = igl.read_triangle_mesh(str(body))
    segments = read(labels)
    legs_and_torso = np.zeros(len(vertices), dtype=bool)
    for key in ("body", "left_leg", "right_leg"):
        legs_and_torso[segments[key]] = True
    faces = faces[legs_and_torso[faces].all(axis=1)]
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    return vertices[edges] * 1000, float(np.ptp(vertices[:, 1]) * 1000)


def section_girth(edges, height):
    y = edges[:, :, 1]
    cross = edges[(y.min(axis=1) <= height) & (y.max(axis=1) > height)]
    if not len(cross):
        return None
    a, b = cross[:, 0], cross[:, 1]
    t = (height - a[:, 1]) / (b[:, 1] - a[:, 1])
    xz = (a + t[:, None] * (b - a))[:, [0, 2]]
    return float(ConvexHull(xz).area)


def skirt_drop(cut):
    stitched = {key for s in cut.stitches for key in (s.a, s.b)}
    drops, weights = [], []
    for name, (waist_key, _) in interfaces(cut).items():
        panel = cut.panels[name]
        top = cut.edge(waist_key)
        waist = panel_point_3d(panel, (top.start + top.end) / 2)[1]
        for i, edge in enumerate(panel.edges):
            if (name, i) not in stitched:
                y = panel_point_3d(panel, (edge.start + edge.end) / 2)[1]
                drops.append(waist - y)
                weights.append(edge.length())
    return float(np.average(drops, weights=weights))


def register(args):
    edges, avatar_height = lower_body_edges(args.body, args.labels)
    rows = []
    for gid in read(args.roster)["ids"]:
        folder = args.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        params = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())["design"]
        original = params["skirt"]["ruffle"]["v"]
        # Only the incoming CAD and its executable opposite action enter the predictor.
        keep = load_garmentcode(native_spec(gid, folder, None, skirt_multiplier=1.05 / original))
        undo = change_width(keep, interfaces(keep), 1 / 1.05)
        body = yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())["body"]
        if abs(body["height"] * 10 - avatar_height) > 1:
            raise ValueError("Garment measurements and registered avatar differ in height")
        waist = 10 * (body["height"] - body["head_l"] - body["waist_line"])
        height = waist - skirt_drop(undo)
        girth = section_girth(edges, height)
        flat = {arm: open_length(cut, True) for arm, cut in (("keep", keep), ("undo", undo))}
        midpoint = sum(flat.values()) / 2
        rows.append({"id": gid, "flat_mm": flat, "waist_mm": waist, "hem_height_mm": height, "body_section_mm": girth,
                     "hip_mm": 10 * body["hips"], "risk": girth is not None and girth > midpoint})
    selected = [r["id"] for r in rows if r["risk"]][:args.per_group]
    if not args.risk_only:
        selected += [r["id"] for r in rows if not r["risk"]][:args.per_group]
    protocol = {"source": digest(Path(__file__)), "roster": digest(args.roster), "body": digest(args.body),
                "labels": digest(args.labels), "rows": rows, "ids": selected, "per_group": args.per_group, "risk_only": args.risk_only,
                "primary": "predict false retention of excess width if the nominal body section exceeds the midpoint of the two flat hems",
                "policy": "rounded target tape; rank flat lengths except on flagged designs where two independently draped soft-reference cuts are used"}
    path = args.out / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Existing clearance registration differs")
    save(path, protocol)


def score(args):
    protocol = read(args.registration)
    targets = read(args.targets / "protocol.json")
    library = read(args.library / "protocol.json")
    if targets["ids"] != protocol["ids"] or library["study"] != digest(args.targets / "protocol.json"):
        raise ValueError("Registered targets or reference library differ")
    rows = []
    for row in protocol["rows"]:
        gid = row["id"]
        if gid not in protocol["ids"]:
            continue
        sid = gid.split("__")[-1]
        trace = read(args.targets / sid / "trace.json")
        refs = read(args.library / sid / "scores.json")["candidates"]
        flat = trace["candidate_hems_mm"]
        if any(abs(row["flat_mm"][arm] - flat[arm]) > 0.01 for arm in flat):
            raise ValueError("Preflight and executable cut lengths differ")
        for obs in trace["observations"]:
            measurement = obs.get("hem_mm")
            choices = dict(flat=None, draped=None)
            if measurement is not None:
                tape = 10 * round(measurement / 10)
                choices["flat"] = choose_lower({a: abs(tape - x) for a, x in flat.items()})
                if all(refs.values()):
                    choices["draped"] = choose_lower({a: abs(tape - x["length_mm"]) for a, x in refs.items()})
            choices["clearance"] = choices["draped" if row["risk"] else "flat"]
            choices["hip"] = choices["draped" if row["hip_mm"] > sum(flat.values()) / 2 else "flat"]
            rows.append({"id": gid, "truth": obs["truth"], "repeat": obs["repeat"], "risk": row["risk"],
                         "choices": choices, "joint": {a: c == obs["truth"] and obs["supplied_joint"] for a, c in choices.items()}})
    save(args.out / "scores.json", {"registration": digest(args.registration), "targets": digest(args.targets / "protocol.json"),
         "library": digest(args.library / "protocol.json"), "source": digest(Path(__file__)), "rows": rows,
         "joint": {k: sum(r["joint"][k] for r in rows) for k in rows[0]["joint"]} if rows else {}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    reg = sub.add_parser("register")
    for name in ("body", "labels", "dataset", "roster", "out"):
        reg.add_argument("--" + name, type=Path, required=True)
    reg.add_argument("--per-group", type=int, default=2)
    reg.add_argument("--risk-only", action="store_true", help="Sample flagged designs only in an additional rank block")
    scorer = sub.add_parser("score")
    for name in ("registration", "targets", "library", "out"):
        scorer.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.mode == "register":
        register(a)
    else:
        score(a)
