"""Read sleeve areas from NeuralTailor point attention and same-sample reference labels."""

import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from compare_drape_surfaces import read_surface, sample_points
from data.panel_classes import PanelClasses
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import NAMES, mesh_at
from scipy.spatial import cKDTree
from test_neuraltailor_cap_drapes import WEIGHTS, model
from test_published_single_gather_edits import atomic_table
from test_transverse_sleeve_tape import panel_registration

KEYS = ("left_f", "left_b", "right_f", "right_b")


def reference_labels(mesh, rest, pose, areas, expected):
    y, fy = rest
    z, fz = pose
    if y.shape != z.shape or not np.array_equal(fy, fz):
        raise ValueError("Different released material connectivity")
    face_ids = {tuple(sorted(f)): i for i, f in enumerate(fy)}
    if len(face_ids) != len(fy):
        raise ValueError("Duplicate released triangle")
    surface = (cKDTree(10 * y), 10 * z, face_ids.keys())
    labels = np.full(len(fy), -1)
    for j, name in enumerate(NAMES):
        faces, hits, _, _, _ = panel_registration(mesh, surface, name)
        owned = set()
        for face in faces:
            candidates = {
                face_ids[k]
                for ids in product(*(hits[i] for i in face))
                if (k := tuple(sorted(ids))) in face_ids
            }
            if len(candidates) != 1:
                raise ValueError("Ambiguous material face correspondence")
            idx = candidates.pop()
            if idx in owned or labels[idx] != -1:
                raise ValueError("Overlapping material face")
            owned.add(idx)
        selected = np.asarray(sorted(owned), dtype=int)
        labels[selected] = j
        if not np.isclose(areas[selected].sum(), expected[j], rtol=1e-8, atol=1e-4):
            raise ValueError("Reference area differs from registered source")
    return labels


@torch.no_grad()
def evaluate(a, n, item, shape, cfg, slots, translation, tmp):
    prior = read(a.network / f"r{n:03}.json")
    library = read(a.calibrated / f"r{n:03}_measurements.json")
    folder = a.data.joinpath(*item["gid"].split("__"))
    sid = folder.name
    pose_path = folder / (sid + "_sim.ply")
    rest_path = folder / (sid + "_boxmesh.ply")
    sp = folder / (sid + "_specification.json")
    if (
        digest(pose_path) != prior["surface"]
        or prior["surface"] != library["pose"]
        or digest(sp) != library["source"]
        or digest(rest_path) != library["box"]
    ):
        raise ValueError("Mismatched registered source")
    pose = read_surface(pose_path, 1)
    v, f = pose
    triangles = v[f]
    # Cross products are twice the triangle area in cm^2.
    area2 = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    areas = 50.0 * area2
    count = cfg["mesh_samples"]
    seed = prior["seed"]
    points, idx = sample_points(pose, count, seed, return_faces=True)
    if not np.array_equal(points, sample_points(pose, count, seed)):
        raise ValueError("Sampling differs from the frozen comparison")
    stats = cfg["standardize"]
    x = torch.tensor(
        (points + translation - stats["f_shift"]) / stats["f_scale"],
        dtype=torch.float32,
    )
    out = shape(x[None])
    weights = out["att_weights"][0].cpu().numpy()
    if (
        weights.shape != (count, shape.max_pattern_size)
        or not np.isfinite(weights).all()
        or weights.min() < -1e-6
        or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError("Invalid per-point panel weights")
    chosen = weights.argmax(axis=1)
    soft = weights[:, slots].mean(axis=0, dtype=np.float64) * areas.sum()
    hard = np.asarray([(chosen == s).mean() * areas.sum() for s in slots])
    # The network readouts above have no original panel labels.
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    mesh = mesh_at(read(sp), tmp, sid, scale)
    membership = reference_labels(
        mesh, read_surface(rest_path, 1), pose, areas, library["drape"]
    )[idx]
    oracle = np.asarray([(membership == j).mean() * areas.sum() for j in range(4)])
    lengths = {}
    for k, values in (
        ("soft_attention", soft),
        ("hard_attention", hard),
        ("sampled_labels", oracle),
    ):
        lengths[k] = dict(zip(KEYS, map(float, values), strict=True))
    diagnostics = []
    for j, (s, k) in enumerate(zip(slots, KEYS, strict=True)):
        label = membership == j
        pred = chosen == s
        diagnostics.append(
            dict(
                rank=n,
                panel=k,
                points=count,
                reference_points=int(label.sum()),
                predicted_points=int(pred.sum()),
                intersection=int(np.sum(label & pred)),
                union=int(np.sum(label | pred)),
                soft_mm2=soft[j],
                hard_mm2=hard[j],
                sampled_oracle_mm2=oracle[j],
                complete_mm2=library["drape"][j],
            )
        )
    return dict(**prior, sampled_areas=lengths, diagnostics=diagnostics)


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    shape, cfg = model(a.upstream, "att")
    shape.save_att_weights = True
    names = PanelClasses(str(a.upstream / cfg["panel_classification"]))
    ids = [names.class_name(i) for i in range(shape.max_pattern_size)]
    slots = [ids.index(k) for k in ("sleeve_lf", "sleeve_lb", "sleeve_rf", "sleeve_rb")]
    orig = read(a.network / "protocol.json")
    enrolled = a.enrollment / "protocol.json"
    if orig["enrollment"] != digest(enrolled) or cfg["mesh_samples"] != 2000:
        raise ValueError("Enrollment or point count differs")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        dict(
            enrollment=digest(enrolled),
            network=digest(a.network / "protocol.json"),
            weights=WEIGHTS["att"],
            library=digest(a.calibrated / "scores.csv"),
            script=digest(Path(__file__)),
            slots=slots,
        ),
    )
    rows = []
    roster = read(enrolled)["roster"]
    for n, item in enumerate(roster[:1] if a.first else roster, 1):
        dest = a.out / f"r{n:03}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                result = evaluate(
                    a,
                    n,
                    item,
                    shape,
                    cfg,
                    slots,
                    np.asarray(orig["translation_cm"]),
                    Path(td),
                )
            record_json(dest, result)
        rows.extend(read(dest)["diagnostics"])
    if not a.first:
        atomic_table(a.out / "measurements.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "data", "enrollment", "network", "calibrated", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
