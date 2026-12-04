"""Transfer labels from an assembled paper template to an unsegmented source drape by proximity."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from compare_drape_surfaces import read_surface, sample_points
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from match_draped_boundary_openings import transfer
from match_draped_export_components import transfer_parts, welded
from material_face_correspondence import reference_labels
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import NAMES, mesh_at
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table


KEYS = ("left_f", "left_b", "right_f", "right_b")


def template_labels(mesh):
    v = np.asarray(mesh.vertices, dtype=float)
    f = np.asarray(mesh.faces, dtype=np.int64)
    face_ids = {tuple(sorted(face)): i for i, face in enumerate(f)}
    if len(face_ids) != len(f):
        raise ValueError("Duplicate template triangles")
    labels = np.full(len(f), -1)
    for j, n in enumerate(NAMES):
        p = mesh.panels[n]
        for face in p.panel_faces:
            tri = tuple(sorted(mesh._get_glob_ids(p, face)))
            idx = face_ids[tri]
            if labels[idx] != -1:
                raise ValueError("Overlapping sleeve patches")
            labels[idx] = j
    return v, f, labels


def readings(mesh, queries):
    v, f, labels = template_labels(mesh)
    dist, ids, _ = igl.point_mesh_squared_distance(np.ascontiguousarray(queries), v, f)
    if np.any(ids < 0) or not np.isfinite(dist).all():
        raise ValueError("Unassigned source face")
    return labels[ids]


def evaluate(a, n, item, tmp):
    base = read(a.network / f"r{n:03}.json")
    lib = read(a.calibrated / f"r{n:03}_measurements.json")
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    sid = folder.name
    pose = folder / (sid + "_sim.ply")
    rest = folder / (sid + "_boxmesh.ply")
    spec = folder / (sid + "_specification.json")
    if (
        digest(pose) != lib["pose"]
        or digest(rest) != lib["box"]
        or digest(spec) != lib["source"]
        or base["surface"] != lib["pose"]
    ):
        raise ValueError("Different test garment")
    mask = {"left": "10", "right": "01"}[item["side"]]
    case = prepare_actions(a.data, dict(**item, mask=mask))
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    v, f = source = read_surface(pose, 1)
    tri = v[f]
    centers = tri.mean(axis=1)
    areas = 50 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    points, ids = sample_points(source, 2000, base["seed"], return_faces=True)
    values = {}
    diagnostics = []
    chosen = {}
    openings = {}
    for label, doc in (("received", case.incoming), ("source", case.source)):
        mesh = mesh_at(doc, tmp, sid, scale)
        if (a.openings or a.export_components) and label == "received":
            vs, fs, labels = template_labels(mesh)
            if a.export_components:
                w, fw = welded(v, f)
                extra, ns, nt = transfer(vs, fs, labels, w, fw)
                extra = {"welded_" + name: x for name, x in extra.items()}
                pieces, openings = transfer_parts(
                    mesh, vs, fs, labels, v, f, fw, controls=a.audit_order
                )
                if a.audit_order:
                    rng = np.random.default_rng(base["seed"])
                    so, vo, fo = (rng.permutation(k) for k in (len(fs), len(v), len(f)))
                    new_f = np.argsort(vo)[f[fo]]
                    _, new_welded = welded(v[vo], new_f)
                    replay, _ = transfer_parts(
                        mesh,
                        vs,
                        fs[so],
                        labels[so],
                        v[vo],
                        new_f,
                        new_welded,
                        controls=True,
                    )
                    openings["permutation_mismatches"] = {
                        m: int(np.count_nonzero(y[fo] != replay[m]))
                        for m, y in pieces.items()
                    }
                extra.update(pieces)
                openings["duplicates"] = len(v) - len(w)
            else:
                extra, ns, nt = transfer(vs, fs, labels, v, f)
            openings.update(template_loops=ns, drape_loops=nt)
            for name, pred in extra.items():
                values[name] = {
                    k: float(areas[pred == j].sum()) for j, k in enumerate(KEYS)
                }
                chosen[name] = pred, areas
        guess = readings(mesh, np.vstack((centers, points)))
        groups = (
            (guess[: len(f)], areas, "mesh"),
            (guess[len(f) :], np.full(len(ids), areas.sum() / len(ids)), "sample"),
        )
        for pred, weights, which in groups:
            name = f"{label}_{which}"
            values[name] = {
                k: float(weights[pred == j].sum()) for j, k in enumerate(KEYS)
            }
            chosen[name] = (pred, weights)
    # The original registration is used only to grade the four geometric transfers.
    truth = reference_labels(mesh, read_surface(rest, 1), source, areas, lib["drape"])
    for name, (pred, weights) in chosen.items():
        true = truth if name.endswith("_mesh") else truth[ids]
        for j, k in enumerate(KEYS):
            diagnostics.append(
                dict(
                    rank=n,
                    method=name,
                    panel=k,
                    intersection_mm2=weights[(pred == j) & (true == j)].sum(),
                    union_mm2=weights[(pred == j) | (true == j)].sum(),
                    predicted_mm2=values[name][k],
                    complete_mm2=lib["drape"][j],
                )
            )
    return dict(**base, sampled_areas=values, diagnostics=diagnostics, **openings)


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    p = a.enrollment / "protocol.json"
    if read(a.network / "protocol.json")["enrollment"] != digest(p) or read(
        a.calibrated / "protocol.json"
    )["enrollment"] != digest(p):
        raise ValueError("Different acquisition cohort")
    record_json(
        a.out / "protocol.json",
        dict(
            enrollment=digest(p),
            network=digest(a.network / "measurements.csv"),
            library=digest(a.calibrated / "scores.csv"),
            script=digest(Path(__file__)),
            audit_order=a.audit_order,
            export_components=digest(
                Path(__file__).with_name("match_draped_export_components.py")
            )
            if a.export_components
            else None,
            openings=digest(
                Path(__file__).with_name("match_draped_boundary_openings.py")
            )
            if a.openings or a.export_components
            else None,
        ),
    )
    roster = read(p)["roster"]
    rows = []
    for n, item in enumerate(roster[:1] if a.first else roster, 1):
        dest = a.out / f"r{n:03}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                result = evaluate(a, n, item, Path(td))
            record_json(dest, result)
        rows.extend(read(dest)["diagnostics"])
    if not a.first:
        atomic_table(a.out / "measurements.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "enrollment", "network", "calibrated", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--openings", action="store_true")
    p.add_argument("--export-components", action="store_true")
    p.add_argument("--audit-order", action="store_true")
    a = p.parse_args()
    if a.audit_order and not a.export_components:
        p.error("--audit-order requires --export-components")
    run(a)
