"""Re-evaluate native seam repairs against the independent released drape after verifying material indexing."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from score_drape_cohort import paired
from trace_draped_seams import directed, extract_curves, get_curves, labeled_curves
from trace_native_transfer import direction


def weld_export(box, sim, faces, sim_faces, label_count):
    if box.shape != sim.shape or not np.array_equal(faces, sim_faces):
        raise ValueError("The released rest and final meshes have different indexing")
    if (
        box.ndim != 2
        or box.shape[1] != 3
        or not np.isfinite(box).all()
        or not np.isfinite(sim).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.size == 0
        or faces.min() < 0
        or faces.max() >= len(box)
    ):
        raise ValueError("Invalid released triangle mesh")
    # UV duplicates are adjacent in the release and coincide in BOTH physical states.
    start = np.r_[
        True,
        np.any(np.diff(box, axis=0) != 0, axis=1)
        | np.any(np.diff(sim, axis=0) != 0, axis=1),
    ]
    if sum(start) != label_count:
        raise ValueError("Released vertex groups differ from the material label count")
    welded_faces = (np.cumsum(start) - 1)[faces]
    if np.any(np.diff(np.sort(welded_faces, axis=1), axis=1) == 0):
        raise ValueError("Welding merged two corners of a triangle")
    return box[start], sim[start], welded_faces


def released_curves(folder):
    import trimesh

    sid = folder.name
    meshes = [
        trimesh.load(folder / (sid + "_" + s + ".ply"), process=False)
        for s in ("boxmesh", "sim")
    ]
    labels = (folder / (sid + "_sim_segmentation.txt")).read_text().splitlines()
    box, sim, faces = weld_export(
        *(np.asarray(m.vertices, dtype=float) * 10 for m in meshes),
        *(np.asarray(m.faces) for m in meshes),
        len(labels),
    )
    return labeled_curves(sim, faces, box, labels, include_rest=True), len(
        meshes[0].vertices
    ) - len(sim)


def geometry_error(source, target):
    a, b = directed(source, target), directed(target, source)
    return {
        "position_mm": (a["mean_mm"] + b["mean_mm"]) / 2,
        "arc_error_mm": abs(a["source_arclength_mm"] - b["source_arclength_mm"]),
    }


def eval_case(study, dataset, gid, entries):
    batch, body, sid = gid.split("__")
    sim = study / "simulations"
    base = sim / sid
    records = {
        arm: json.loads((base / arm / "result.json").read_text())
        for arm in ("native", "raw", "model", "length")
    }
    if any(
        r["protocol"]["id"] != gid or r["protocol"]["arm"] != arm
        for arm, r in records.items()
    ):
        raise ValueError("Candidate ID or arm mismatch")
    native = Path(records["native"]["drape"]["final_mesh"]).parent
    rerun = extract_curves(native, sid, include_rest=True)
    curves = {"native": {i: v[1] for i, v in rerun.items()}}
    for arm in ("raw", "model", "length"):
        alias = records[arm].get("same_geometry_as")
        curves[arm] = curves[alias] if alias else get_curves(sim, sid, arm)
    folder = dataset / batch / body / sid
    digest = hashlib.sha256(
        (folder / (sid + "_specification.json")).read_bytes()
    ).hexdigest()
    if digest != records["native"]["protocol"]["spec_sha256"]:
        raise ValueError("Release and native rerun patterns differ")
    result = {"id": gid, "rows": []}
    source = {}
    try:
        source, result["uv_duplicates"] = released_curves(folder)
    except ValueError as exc:
        result["release_index_failure"] = str(exc)
    for original in entries:
        i = original["native_stitch"]
        comp = original["comparator"]
        row = dict(original)
        result["rows"].append(row)
        if i not in source or i not in rerun:
            row["unavailable"] = "untraced_reference"
            continue
        ref0, ref1 = rerun[i], source[i]
        if ref0[0].shape != ref1[0].shape:
            row["unavailable"] = "rest_sample_count"
            continue
        # Require the complete ordered rest curve to coincide, also accepting reversed orientation.
        rest = max_error(ref0[0], ref1[0])
        row["rest_max_error_mm"] = rest
        if rest > 0.001:
            row["unavailable"] = "rest_geometry"
            continue
        if "position_mm" not in original:
            row["unavailable"] = "missing_candidate"
            continue
        a, b = curves["model"][i], curves[comp][i]
        for name, ref in (("rerun", ref0), ("release", ref1)):
            left, right = geometry_error(a, ref[1]), geometry_error(b, ref[1])
            delta = {k: left[k] - right[k] for k in left}
            if name == "rerun" and any(
                abs(val - original[k]) > 1e-6 for k, val in delta.items()
            ):
                raise ValueError("Reference replay differs from archived transfer")
            row[name] = delta
        row["reference_difference"] = geometry_error(ref0[1], ref1[1])
    return result


def max_error(a, b):
    return float(min(np.linalg.norm(a - v, axis=1).max() for v in (b, b[::-1])))


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        k = (
            r["comparator"],
            r["group"],
            direction(r["model_minus_comparator_2d_residual_mm"], 0.1),
        )
        groups["/".join(k)].append(r)
    report = {}
    for group, items in groups.items():
        ok = [r for r in items if "release" in r]
        out = {
            "targeted": len(items),
            "comparable": len(ok),
            "missing": dict(
                Counter(r["unavailable"] for r in items if "unavailable" in r)
            ),
        }
        for metric in ("position_mm", "arc_error_mm"):
            cross = Counter(
                (
                    direction(r["rerun"][metric], 1e-6),
                    direction(r["release"][metric], 1e-6),
                )
                for r in ok
            )
            garments = defaultdict(list)
            for r in ok:
                garments[r["id"]].append(r)
            means = {
                name: [
                    float(np.mean([r[name][metric] for r in cases]))
                    for cases in garments.values()
                ]
                for name in ("rerun", "release", "reference_difference")
            }
            out[metric] = {
                "rerun_to_release": {"_to_".join(k): v for k, v in cross.items()},
                "by_garment": {
                    name: paired(val, np.zeros(len(val))) for name, val in means.items()
                },
            }
        report[group] = out
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "dataset", "transfer", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--limit", type=int, default=36)
    a = p.parse_args()
    if not 1 <= a.limit <= 36:
        p.error("Expected between one and 36 garments")
    ids = (a.study / "ids.txt").read_text().splitlines()
    original = json.loads(a.transfer.read_text())["seams"]
    by_id = defaultdict(list)
    for r in original:
        by_id[r["id"]].append(r)
    if len(set(ids)) != 36 or len(ids) != 36 or set(by_id) - set(ids):
        raise ValueError("Unexpected prospective roster")
    cases = [eval_case(a.study, a.dataset, gid, by_id[gid]) for gid in ids[: a.limit]]
    rows = [r for case in cases for r in case["rows"]]
    with a.out.open("x") as out:
        json.dump(
            {"designs": len(cases), "summary": aggregate(rows), "cases": cases},
            out,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
