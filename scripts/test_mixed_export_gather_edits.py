"""Recover four possible sleeve intents from anonymous export components under two receipt substitutions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare_drape_surfaces import read_surface
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from infer_draped_sleeve_panels_from_receipt import template_labels
from infer_missing_unilateral_amount_from_area import material
from localize_sleeve_damage import digest
from match_draped_export_components import transfer_parts, welded
from material_face_correspondence import reference_labels
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import mesh_at
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import infer, prepare_actions
from test_published_single_gather_edits import atomic_table


def measure(faces, labels):
    return np.array([faces[labels == j].sum() for j in range(4)])


def grid_for(actions):
    grid = []
    for side, (lo, hi) in enumerate(actions.bounds):
        nodes = []
        for value in np.linspace(lo, hi, 5):
            qs = [1.0, 1.0]
            qs[side] = float(value)
            doc = actions.candidate(tuple(qs))
            nodes.append((float(value), material(doc) if doc is not None else None))
        grid.append(nodes)
    return grid


def evaluate(data, rank, item, threshold, tmp):
    folder = data.joinpath(*item["gid"].split("__"))
    sid = folder.name
    v, f = pose = read_surface(folder / (sid + "_sim.ply"), 1)
    rest = read_surface(folder / (sid + "_boxmesh.ply"), 1)
    _, fw = welded(v, f)
    tri = v[f]
    areas = 50 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    rows = []
    for arm, received in (("plain", (1.0, 1.0)), ("both_1.50", (1.5, 1.5))):
        actions = prepare_actions(data, item, received)
        if actions.incoming is None:
            raise ValueError("Registered receipt could not be constructed")
        mesh = mesh_at(actions.incoming, tmp, sid, scale)
        vs, fs, template = template_labels(mesh)
        predictions, details = transfer_parts(
            mesh, vs, fs, template, v, f, fw, controls=True
        )
        grid = grid_for(actions)
        # Original specification and material IDs enter only the independent grading controls.
        if arm == "plain":
            grading_mesh = mesh_at(actions.source, tmp, sid, scale)
            try:
                truth = reference_labels(grading_mesh, rest, pose, areas)
                reference_status = "complete"
            except ValueError as exc:
                if str(exc) not in (
                    "Ambiguous material face correspondence",
                    "Overlapping material face",
                ):
                    raise
                truth = None
                reference_status = str(exc)
        methods = {
            "keep_receipt": (received, None),
            "declared": (actions.declared, None),
        }
        for name, labels in {**predictions, "registered": truth}.items():
            obs = measure(areas, labels) if labels is not None else None
            qs = (
                infer(grid, obs, threshold)
                if obs is not None and np.all(obs > 0)
                else None
            )
            methods[name] = (qs, labels)
        for name, (qs, labels) in methods.items():
            selected = "" if qs is None else "".join(str(int(q > 1)) for q in qs)
            rp, ep = actions.grade(qs)
            tagged = labels is not None and truth is not None
            rows.append(
                dict(
                    rank=rank,
                    arm=arm,
                    source_mask=item["mask"],
                    method=name,
                    selected=selected,
                    returned=int(qs is not None),
                    exact=int(selected == item["mask"]),
                    false_gathers=sum(
                        x == "1" and y == "0" for x, y in zip(selected, item["mask"])
                    ),
                    missed_gathers=sum(
                        x == "0" and y == "1" for x, y in zip(selected, item["mask"])
                    ),
                    repair=rp["full"],
                    edit=ep["full"],
                    joint=rp["full"] * ep["full"],
                    repair_mm=rp["sleeve_mm"],
                    edit_mm=ep["sleeve_mm"],
                    left_q=qs[0] if qs is not None else None,
                    right_q=qs[1] if qs is not None else None,
                    reference_status=reference_status,
                    intersection_mm2=(
                        areas[(labels == truth) & (truth >= 0)].sum()
                        if tagged
                        else None
                    ),
                    union_mm2=(
                        sum(areas[(labels == j) | (truth == j)].sum() for j in range(4))
                        if tagged
                        else None
                    ),
                    **details,
                )
            )
    return rows


def run(a):
    p = a.cohort / "protocol.json"
    cohort, original = read(p), read(a.first_cohort / "protocol.json")
    if cohort["manifests"] != original["manifests"]:
        raise ValueError("Changed split")
    if p != a.first_cohort / "protocol.json" and (
        cohort["first_window"] != digest(a.first_cohort / "protocol.json")
        or {x["gid"] for x in cohort["roster"]} & {x["gid"] for x in original["roster"]}
    ):
        raise ValueError("Overlapping windows or changed reference")
    calibration = read(a.calibration / "protocol.json")
    if calibration["enrollment"] != digest(a.first_cohort / "protocol.json"):
        raise ValueError("Changed plain tolerance calibration")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        dict(
            cohort=digest(p),
            first_cohort=digest(a.first_cohort / "protocol.json"),
            calibration=digest(a.calibration / "protocol.json"),
            tolerance=calibration["plain_tolerance"],
            scripts={
                s: digest(Path(__file__).with_name(s))
                for s in (
                    Path(__file__).name,
                    "match_draped_export_components.py",
                    "test_mixed_missing_gathers.py",
                    "material_face_correspondence.py",
                )
            },
            receipts=[[1, 1], [1.5, 1.5]],
            future_increment=0.05,
            cuts="observed",
            body_frame="known",
            source_gather_count="hidden",
        ),
    )
    rows = []
    for n, item in enumerate(cohort["roster"][:1] if a.first else cohort["roster"], 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as d:
                atomic_table(
                    dest,
                    evaluate(a.data, n, item, calibration["plain_tolerance"], Path(d)),
                )
        rows.extend(table(dest))
    if not a.first:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "cohort", "first_cohort", "calibration", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--first", action="store_true")
    run(parser.parse_args())
