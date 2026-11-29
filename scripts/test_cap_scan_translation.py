"""Measure sensitivity of local sleeve-shape decisions to a displaced target scan."""

import argparse
from pathlib import Path

import igl
import numpy as np
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from scipy.spatial import cKDTree
from score_cap_local_surfaces import case_geometry

OFFSETS = {
    "aligned": (0, 0, 0),
    "left": (-10, 0, 0),
    "right": (10, 0, 0),
    "back": (0, 0, -10),
    "front": (0, 0, 10),
}


def align_translation(observation, region, trees):
    shift = np.zeros(3)
    for _ in range(16):
        moved = observation + shift
        far = moved[region.query(moved)[0] > 100]
        if len(far) < 3:
            return None
        offsets, errors = [], []
        for tree in trees:
            distances, nearest = tree.query(far)
            offsets.append(tree.data[nearest] - far)
            errors.append(distances)
        errors = np.mean(errors, axis=0)
        trim = errors <= np.quantile(errors, 0.75)
        update = np.mean(offsets, axis=0)[trim].mean(axis=0)
        shift += update
        if np.linalg.norm(update) < 0.01:
            break
    return shift


def mean_distance(points, mesh):
    d, _, _ = igl.point_mesh_squared_distance(points, *mesh)
    return np.sqrt(np.maximum(d, 0)).mean()


def local_costs(meshes, points, target, actions, region, shift):
    observed = points[target] + shift
    local = observed[region.query(observed)[0] <= 50]
    out = {}
    for action in actions:
        samples = points[action]
        near = samples[region.query(samples)[0] <= 50]
        if not len(local) or not len(near):
            return {}
        out[action[:-1]] = float(
            (
                mean_distance(local, meshes[action])
                + mean_distance(near - shift, meshes[target])
            )
            / 2
        )
    return out


def trial(a, gid, item):
    meshes, points, sites, _, chosen = case_geometry(a, gid, item)
    base = read(a.control / (gid.split("__")[-1] + ".json"))
    if base["id"] != gid or set(base["ratio_selected"]) != chosen:
        raise ValueError("Original geometric support changed")
    rows = {}
    for j in range(2):
        actions = ["keep" + str(j), "repair" + str(j)]
        if not all(k in sites for k in actions):
            continue
        region = cKDTree(np.concatenate([sites[k] for k in actions]))
        trees = [cKDTree(meshes[k][0]) for k in actions]
        for target in ("plain0", "plain1", "gather0", "gather1"):
            if target not in points:
                continue
            key = f"{target}_vs_{j}"
            rows[key] = row = {}
            for pose, displacement in OFFSETS.items():
                offset = np.array(displacement, dtype=float)
                measured = points[target][::10] + offset
                fitted = align_translation(measured, region, trees)
                raw = local_costs(meshes, points, target, actions, region, offset)
                restored = (
                    {}
                    if fitted is None
                    else local_costs(
                        meshes, points, target, actions, region, offset + fitted
                    )
                )
                if pose == "aligned":
                    if set(raw) != set(base["scores"][key]["50"]):
                        raise ValueError(
                            "Registered zero-offset candidates did not replay"
                        )
                    for action, value in raw.items():
                        if not np.isclose(
                            value,
                            base["scores"][key]["50"][action]["cost_mm"],
                            atol=1e-9,
                            rtol=0,
                        ):
                            raise ValueError(
                                "Registered zero-offset cost did not replay"
                            )
                row[pose] = {
                    "raw": raw,
                    "fitted": restored,
                    "correction_mm": None if fitted is None else fitted.tolist(),
                }
    return {"id": gid, "scores": rows}


def run(a):
    manifest = read(a.images / "summary.json")
    if read(a.control / "protocol.json")["images"] != digest(a.images / "summary.json"):
        raise ValueError("Different control roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "images": digest(a.images / "summary.json"),
            "support": digest(Path(__file__).with_name("score_cap_local_surfaces.py")),
            "control": digest(a.control / "summary.json"),
            "translations_mm": {k: list(v) for k, v in OFFSETS.items()},
        },
    )
    cases = {}
    for gid, item in manifest.items():
        file = a.out / (gid.split("__")[-1] + ".json")
        if not file.exists():
            record_json(file, trial(a, gid, item))
        case = read(file)
        if case["id"] != gid:
            raise ValueError("Saved case has different identity")
        cases[gid] = case["scores"]
    summary = {}
    for poses, group in ((["aligned"], "aligned"), (list(OFFSETS)[1:], "shifted")):
        for method in ("raw", "fitted"):
            passes = []
            for case in cases.values():
                correct = 0
                for q, row in case.items():
                    for p in poses:
                        costs = row[p][method]
                        if costs:
                            sign = 1 if q.startswith("gather") else -1
                            correct += sign * (costs["repair"] - costs["keep"]) > 0
                passes.append(correct)
            summary[group + "/" + method] = {
                "contrasts": sum(passes),
                "garments": sum(n == 8 * len(poses) for n in passes),
            }
    record_json(a.out / "summary.json", {"garments": len(cases), "counts": summary})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "references", "candidates", "control", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    a.infer_joins = True
    run(a)
