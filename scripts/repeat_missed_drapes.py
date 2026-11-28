"""Repeat the missed admissions on fresh meshes to measure the stability of each 3D ranking."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from compare_drape_surfaces import directed, read_surface
from prepare_localized_drape_cohort import link
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples

from sewable.core.pattern import load_garmentcode

ARMS = ("native", "raw", "first", "calibrated")


def prepare(a):
    trace = json.loads(a.trace.read_text())
    cases = {r["id"]: r for r in trace["cases"]}
    missed = trace["summary"]["all_complete"]["released_mm"]["first"]["missed"]
    studies = {"bounded": a.bounded, "uniform": a.uniform, "calibrated": a.calibrated}
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in missed:
        gid, choice = row["id"], row["selected"]
        if choice not in studies or row["eligible_winners"] != ["calibrated"]:
            raise ValueError(
                "The observed failure mechanism differs from this repeat protocol"
            )
        sid = gid.split("__")[-1]
        inputs = {
            "raw": a.bounded / sid / "raw",
            "first": studies[choice] / sid / "model",
            "calibrated": a.calibrated / sid / "model",
        }
        dest = a.out / sid
        dest.mkdir(exist_ok=True)
        pts = {}
        hashes = {}
        for arm, source in inputs.items():
            link(source, dest / arm)
            path = source / (sid + "_specification.json")
            hashes[arm] = hashlib.sha256(path.read_bytes()).hexdigest()
            pts[arm] = samples(load_garmentcode(path, derive_flip=False))
        difference = np.linalg.norm(pts["first"] - pts["calibrated"], axis=1)
        if hashes["first"] == hashes["calibrated"]:
            raise ValueError("Selected different labels for identical geometry")
        baseline = cases[gid]["candidates"]
        manifest.append(
            {
                "id": gid,
                "first": choice,
                "hashes": hashes,
                "original": {
                    key: {
                        arm: baseline[k][key]
                        for arm, k in (
                            ("raw", "raw"),
                            ("first", choice),
                            ("calibrated", "calibrated"),
                        )
                    }
                    for key in ("released_mm", "rerun_mm")
                },
                "boundary_difference_mm": {
                    "mean": float(difference.mean()),
                    "max": float(difference.max()),
                },
            }
        )
    if len(manifest) != 3:
        raise ValueError("Expected the three observed misses")
    record_json(a.out / "manifest.json", manifest)
    ids = "".join(r["id"] + "\n" for r in manifest)
    path = a.out / "ids.txt"
    if path.exists() and path.read_text() != ids:
        raise ValueError("Previously recorded selection differs")
    path.write_text(ids)


def evaluate_run(row, folder, cfg, seen):
    gid = row["id"]
    sid = gid.split("__")[-1]
    meshes, release = {}, {}
    failures = {}
    for arm in ARMS:
        run = json.loads((folder / sid / arm / "result.json").read_text())
        p = run["protocol"]
        if (p["id"], p["arm"], p["config_sha256"]) != (gid, arm, cfg):
            raise ValueError("Repeat identity mismatch")
        if arm != "native" and p["spec_sha256"] != row["hashes"][arm]:
            raise ValueError("Geometry changed between repetitions")
        if fail := run.get("failure"):
            failures[arm] = fail
            continue
        path = Path(run["drape"]["final_mesh"]).resolve()
        if not path.is_relative_to((folder / sid).resolve()) or path in seen:
            raise ValueError("Repeated runs must produce separate meshes")
        seen.add(path)
        meshes[arm] = read_surface(path, 10)
        if arm != "native":
            d = run["distance"]
            release[arm] = (
                d["candidate_to_reference"]["mean_mm"]
                + d["reference_to_candidate"]["mean_mm"]
            ) / 2
    repeat = {}
    if "native" in meshes:
        for arm in ("raw", "first", "calibrated"):
            if arm in meshes:
                repeat[arm] = (
                    directed(meshes[arm], meshes["native"], 20000, 0)["mean_mm"]
                    + directed(meshes["native"], meshes[arm], 20000, 1)["mean_mm"]
                ) / 2
    return {"released_mm": release, "rerun_mm": repeat, "failures": failures}


def score(a):
    rows = json.loads((a.study / "manifest.json").read_text())
    cfg = hashlib.sha256(a.config.read_bytes()).hexdigest()
    folders = [p.resolve() for p in a.repeat]
    if len(set(folders)) != 2 or len(folders) != 2:
        raise ValueError("Expected two fresh repeat directories")
    seen = set()
    cases = []
    for r in rows:
        results = [r["original"], *(evaluate_run(r, p, cfg, seen) for p in folders)]
        comparisons = {}
        for key in ("released_mm", "rerun_mm"):
            metrics = []
            for study in results:
                v = study[key]
                if not {"first", "calibrated", "raw"} <= v.keys():
                    metrics.append(None)
                else:
                    metrics.append(
                        {
                            arm + "_minus_raw_mm": v[arm] - v["raw"]
                            for arm in ("first", "calibrated")
                        }
                        | {"calibrated_minus_first_mm": v["calibrated"] - v["first"]}
                    )
            comparisons[key] = metrics
        cases.append(
            {
                "id": r["id"],
                "first": r["first"],
                "boundary_difference_mm": r["boundary_difference_mm"],
                "runs": results,
                "comparisons": comparisons,
            }
        )
    record_json(a.out, {"order": ["original", "repeat_1", "repeat_2"], "cases": cases})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep, judge = sub.add_parser("prepare"), sub.add_parser("score")
    for command, keys in (
        (prep, ("trace", "bounded", "uniform", "calibrated", "out")),
        (judge, ("study", "config", "out")),
    ):
        for key in keys:
            command.add_argument("--" + key, type=Path, required=True)
    judge.add_argument("--repeat", type=Path, nargs=2, required=True)
    a = parser.parse_args()
    if a.action == "prepare":
        prepare(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
