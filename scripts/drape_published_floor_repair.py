"""Follow a registered near-floor paper failure through cold 3D assembly and a 20 mm edit."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from audit_published_hem_body_contacts import inspect, native_avatar
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from drape_published_length_feedback import hems
from drape_transverse_sleeve_repair import read_tracks
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_published_plain_sleeve_reach import table
from register_paired_sleeve_bodies import load_yaml
from resolve_plain_sleeve_reach import right_front
from score_released_routed_seams import curve_distance
from test_archived_sleeve_reach import evidence
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode


def prepare(a):
    parent = read(a.frozen / "protocol.json")
    ro = read(a.study / "registration.json")
    meta = read(a.control / "protocol.json")
    if (
        parent["source"] != digest(a.study / "registration.json")
        or meta["registry"] != parent["source"]
        or digest(a.body) != meta["body"]
        or digest(a.config) != meta["config"]
        or digest(a.sim) != meta["simulator"]
    ):
        raise ValueError("Different roster, collider, solver or cloth configuration")
    d = a.dataset.joinpath(*ro["published_plain"][a.rank - 1]["gid"].split("__"))
    ref = a.dataset.joinpath(*ro["cases"][meta["rank"] - 1]["gid"].split("__"))
    meas = d / (d.name + "_body_measurements.yaml")
    body = load_yaml(meas)["body"]
    if (
        d.parent.name != "default_body"
        or body != load_yaml(ref / (ref.name + "_body_measurements.yaml"))["body"]
    ):
        raise ValueError("Another avatar is required")
    c = ro["published_plain"][a.rank - 1]
    sp = d / (d.name + "_specification.json")
    if (
        digest(sp) != c["spec"]
        or digest(d / (d.name + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Changed source cut")
    (inc,) = [
        r
        for r in parent["cases"].values()
        if r["rank"] == a.rank
        and r["history"] == "plain"
        and r["condition"] == "substituted"
    ]
    path = Path(inc["receipt"])
    if digest(path) != inc["paper_digest"]:
        raise ValueError("Changed registered donor")
    (model,) = [
        r
        for r in table(a.frozen / "ease_scores.csv")
        if int(r["rank"]) == a.rank
        and r["history"] == "plain"
        and r["condition"] == "intact"
        and r["method"] == "model_upper"
    ]
    if model["selected"] != "0":
        raise ValueError("Registered model did not select plain")
    arm = 10 * body["arm_length"]
    released = d / (d.name + "_sim.ply")
    rest = d / (d.name + "_boxmesh.ply")
    xyz, faces = igl.read_triangle_mesh(str(released))
    uvw, rest_faces = igl.read_triangle_mesh(str(rest))
    if not np.array_equal(faces, rest_faces):
        raise ValueError("Released surface changed material connectivity")
    _, keep, inverse = np.unique(
        np.column_stack((xyz, uvw)), axis=0, return_index=True, return_inverse=True
    )
    vertices, triangles = xyz[keep], inverse.ravel()[faces]
    contacts, _ = inspect(
        vertices, triangles, ["cloth"] * len(vertices), *native_avatar(a.body)
    )
    record_json(
        a.out / "released_quality.json",
        {
            "surface": digest(released),
            "rest": digest(rest),
            "body": digest(a.body),
            "cloth_pairs": intersections(vertices, triangles)["triangle_pairs"],
            "avatar_pairs": contacts["avatar_pairs"],
            "inside_vertices": contacts.get("inside_vertices"),
        },
    )
    src = read(sp)
    target = load_garmentcode(src)
    local = relative(src, native_spec(c["gid"], d, None), read(path))
    with TemporaryDirectory(dir=a.out) as td:
        w = Path(td)
        p = w / "input.json"
        p.write_text(json.dumps(local))
        prior, mid, rounded = [w / (s + ".json") for s in ("prior", "mid", "rounded")]
        repair(p, model["emitted_symbol"], arm, prior, consistent=False)
        kw = {"absolute": True, "program_bounds": True, "floor_tolerance_mm": 0.1}
        details = edit_file(p, mid, arm, 1, **kw)
        bounds = details["right_sleeve_f"]["interval_mm"]
        length = right_front(target, arm)[0]
        interval, bits, ok = evidence("rounded_mm", length, *bounds)
        if bounds[1] - bounds[0] <= 6 or bits != 10 or ok != 1:
            raise ValueError("Length message unavailable")
        edit_file(
            p,
            rounded,
            arm,
            1,
            **kw,
            plain_reach_range_mm=interval,
            project_evidence=True,
        )
        raw = {
            "source": src,
            "original": read(prior),
            "midpoint": read(mid),
            "rounded_mm": read(rounded),
        }
    prior_grades = {
        r["method"]: r
        for r in table(a.grade)
        if int(r["rank"]) == a.rank and float(r["tolerance_mm"]) == 0.1
    }
    paths = {}
    flat = []
    for name, doc in raw.items():
        if name != "source":
            g = score(doc, target)
            reg = prior_grades[name]
            if (
                g["full"] != int(reg["repair"])
                or abs(g["sleeve_mm"] - float(reg["sleeve_upper_mm"])) > 1e-5
            ):
                raise ValueError("Different prior two-dimensional score")
        reach = measurements(load_garmentcode(doc), arm)["right_sleeve_f"][0]
        edited = lengthen(doc, arm, reach + 20, "fraction")
        moved = measurements(load_garmentcode(edited), arm)["right_sleeve_f"][0] - reach
        if abs(moved - 20) > 1e-5:
            raise ValueError("Edit amount changed")
        for step, x in (("repair", doc), ("edit", edited)):
            pat = x["pattern"]
            order = [k for k in pat["panel_order"] if k is not None]
            if len(order) != len(pat["panels"]) or set(order) != set(pat["panels"]):
                raise ValueError("Changed panel order")
            pat["panel_order"] = order
            x.setdefault("parameters", {})
            x.setdefault("parameter_order", [])
            dest = a.out / step / name / sp.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            registered_spec(dest, x, create=True)
            paths[step, name] = dest
            if len(hems(read(dest), arm)) != 4:
                raise ValueError("Cannot trace all four hems")
            true = load_garmentcode(read(paths[step, "source"]))
            flat.append(
                dict(
                    step=step,
                    method=name,
                    actual_edit_mm=moved,
                    **score(read(dest), true),
                )
            )
    with TemporaryDirectory(dir=a.out) as td:
        temp = Path(td) / "flat.csv"
        save(temp, flat)
        temp.replace(a.out / "flat.csv")
    record_json(
        a.out / "protocol.json",
        {
            "rank": a.rank,
            "roster": parent["source"],
            "frozen": digest(a.frozen / "protocol.json"),
            "grade": digest(a.grade),
            "config": digest(a.config),
            "body": digest(a.body),
            "body_measurements": digest(meas),
            "simulator": digest(a.sim),
            "study_script": digest(Path(__file__)),
            "cuts": {s + "_" + k: digest(v) for (s, k), v in paths.items()},
        },
    )
    return arm, paths


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    a.config = a.control / "release_config.yaml"
    a.resolution = load_yaml(a.config)["sim"]["config"]["resolution_scale"]
    a.sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    arm, paths = prepare(a)
    if a.prepare_only:
        return
    score_cold_paths(a, arm, paths, ("source", "original", "midpoint", "rounded_mm"))


def score_cold_paths(a, arm, paths, methods):
    body = native_avatar(a.body)
    rows = []
    for step in ("repair", "edit"):
        ref = None
        for name in methods:
            path = paths[step, name]
            cap, q = curves(path, 0, a, a.sim, False)
            row = {
                "step": step,
                "method": name,
                "completed": int(cap is not None),
                "clean": 0,
                "static": None,
                "solver_self": None,
                "solver_body": None,
                "cloth_pairs": None,
                "avatar_pairs": None,
                "inside_vertices": None,
                "valid_pair": 0,
                "cap_mm": None,
                "hem_mm": None,
            }
            if cap is not None:
                mesh = Path(read(path.parent / "0/drape.json")["final_mesh"])
                v, f = igl.read_triangle_mesh(str(mesh))
                labels = (
                    mesh.with_name(mesh.stem + "_segmentation.txt")
                    .read_text()
                    .splitlines()
                )
                contacts, _ = inspect(v, f, labels, *body)
                cross = intersections(v, f)["triangle_pairs"]
                good = bool(
                    clean(q)
                    and cross == 0
                    and contacts["avatar_pairs"] == 0
                    and contacts.get("inside_vertices") == 0
                )
                with TemporaryDirectory(dir=a.out) as td:
                    hem = read_tracks(
                        read(path), mesh, a.resolution, Path(td), hems(read(path), arm)
                    )
                if name == "source":
                    ref = (good, cap, hem)
                row.update(
                    clean=int(good),
                    static=int(q["static"]),
                    solver_self=q["self_collisions"],
                    solver_body=q["body_collisions"],
                    cloth_pairs=cross,
                    avatar_pairs=contacts["avatar_pairs"],
                    inside_vertices=contacts.get("inside_vertices"),
                )
                if ref and ref[0] and good:
                    row.update(
                        valid_pair=1,
                        cap_mm=np.mean(
                            [curve_distance(x, ref[1][k]) for k, x in cap.items()]
                        ),
                        hem_mm=np.mean(
                            [curve_distance(x, ref[2][k]) for k, x in hem.items()]
                        ),
                    )
            rows.append(row)
            with TemporaryDirectory(dir=a.out) as td:
                temp = Path(td) / "scores.csv"
                save(temp, rows)
                temp.replace(a.out / "scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "dataset",
        "study",
        "frozen",
        "grade",
        "control",
        "body",
        "system",
        "texture",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
