"""Use shared material vertices and two independent drapes per registration to measure seam motion."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from trace_draped_seams import extract_curves


def fields(states):
    base = states["uniform_1"][0]
    if len(base) < 3 or np.linalg.norm(base[0] - base[-1]) < 1e-3:
        raise ValueError("Expected an open polyline with distinct endpoints")
    rest, final = {}, {}
    for arm, (box, sim) in states.items():
        if len(box) != len(base):
            raise ValueError("Counts differ")
        distances = [
            np.linalg.norm(base[[0, -1]] - x[[0, -1]], axis=1).max()
            for x in (box, box[::-1])
        ]
        if min(distances) > 1e-3 or max(distances) < 1e-3:
            raise ValueError("Unmatched endpoints in the rest mesh")
        flip = distances[1] < distances[0]
        rest[arm], final[arm] = (box[::-1], sim[::-1]) if flip else (box, sim)
    for mode in ("central", "uniform"):
        if not np.allclose(rest[mode + "_1"], rest[mode + "_2"], rtol=0, atol=1e-5):
            raise ValueError("Repeated material mesh differs")
    report = {}
    for metric in ("body", "centered", "pair_distances"):
        coords = {}
        for k, x in final.items():
            if metric == "body":
                coords[k] = x
            elif metric == "centered":
                coords[k] = x - x.mean(axis=0)
            else:
                coords[k] = pdist(x)[:, None]
        u, v = coords["uniform_1"], coords["uniform_2"]
        c, d = coords["central_1"], coords["central_2"]

        def ms(x):
            return float(np.sum(x * x, axis=1).mean())

        # Crossed contrast removes the estimated variance of both within-condition replicates.
        estimate = float(
            np.sum((c - u) * (d - v) + (c - v) * (d - u), axis=1).mean() / 2
        )
        report[metric] = {
            "within_uniform_rms_mm": np.sqrt(ms(u - v)),
            "within_central_rms_mm": np.sqrt(ms(c - d)),
            "across_rms_mm": [np.sqrt(ms(i - j)) for i in (c, d) for j in (u, v)],
            "repeat_corrected_sq_mm": estimate,
        }
    return {"n": len(base), "metrics": report}


def registered_meshes(study):
    sel = json.loads((study / "selection.json").read_text())
    idx = sel["native_stitch"]
    short = int(np.argmin(sel["edge_lengths_mm"]))
    modes = [
        json.loads((study / (k + ".json")).read_text())[str(idx)]
        for k in ("uniform", "central")
    ]
    if modes[0]["intervals"] != modes[1]["intervals"] or not np.array_equal(
        np.array(modes[0]["marks"])[:, short], np.array(modes[1]["marks"])[:, short]
    ):
        raise ValueError("The receiving edge must use identical material coordinates")
    meshes = {}
    for label in ("uniform_1", "uniform_2", "central_1", "central_2"):
        r = json.loads((study / label / "result.json").read_text())
        mode = label.split("_")[0]
        if r["inputs"] != {
            "label": label,
            "spec": sel["spec_sha256"],
            "config": sel["config_sha256"],
            "marks": sel["condition_sha256"][mode],
            "texture": sel["texture_sha256"],
        }:
            raise ValueError("Mismatched inputs")
        digest = hashlib.sha256((study / (mode + ".json")).read_bytes()).hexdigest()
        if (
            digest != r["inputs"]["marks"]
            or r["drape"].get("registration_sha256") != digest
        ):
            raise ValueError(
                "Simulator registration does not match the measured control"
            )
        mesh = Path(r["drape"]["final_mesh"]).resolve()
        if mesh in meshes.values() or not mesh.is_relative_to(
            (study / label).resolve()
        ):
            raise ValueError("Expected independent drapes")
        meshes[label] = mesh
    return sel, meshes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sel, meshes = registered_meshes(a.study)
    idx = sel["native_stitch"]
    sid = sel["id"].split("__")[-1]
    all_curves = {
        label: extract_curves(mesh.parent, sid, include_rest=True)
        for label, mesh in meshes.items()
    }
    shared = set.intersection(*(set(x) for x in all_curves.values()))
    results, skipped = {}, {}
    for i in sorted(shared):
        try:
            results[i] = fields({k: v[i] for k, v in all_curves.items()})
        except ValueError as e:
            if i == idx:
                raise
            skipped[i] = str(e)
    if results[idx]["n"] != sum(sel["intervals"]) + 1:
        raise ValueError("Incomplete target seam")
    with a.out.open("x") as f:
        json.dump(
            {
                "id": sel["id"],
                "target": idx,
                "traced": results,
                "skipped": skipped,
                "missing": sorted(
                    set.union(*(set(x) for x in all_curves.values())) - shared
                ),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
