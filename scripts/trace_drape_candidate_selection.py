"""Explain missed native drape repairs and test geometry-only tie breakers on fixed candidates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from compare_drape_surfaces import directed, read_surface
from score_drape_cohort import paired
from score_repair_geometry import samples

from sewable.core.pattern import load_garmentcode

MENU = ("raw", "bounded", "length", "uniform", "calibrated")


def study_arms(args):
    return {
        "raw": (args.bounded, "raw"),
        "bounded": (args.bounded, "model"),
        "length": (args.bounded, "length"),
        "uniform": (args.uniform, "model"),
        "calibrated": (args.calibrated, "model"),
    }


def load_export(study, gid, arm):
    sid = gid.split("__")[-1]
    spec = study / sid / arm / (sid + "_specification.json")
    pattern = load_garmentcode(spec, derive_flip=False)
    topology = {k: tuple(map(tuple, p.endpoints)) for k, p in pattern.panels.items()}
    return samples(pattern), topology, hashlib.sha256(spec.read_bytes()).hexdigest()


def record(study, gid, arm, config, signature=None):
    sid = gid.split("__")[-1]
    data = json.loads((study / "simulations" / sid / arm / "result.json").read_text())
    p = data["protocol"]
    if (p["id"], p["arm"], p["config_sha256"]) != (gid, arm, config):
        raise ValueError("Unpaired native simulation record")
    if signature is not None and signature != p["spec_sha256"]:
        raise ValueError("Exported geometry differs from simulated input")
    return data


def choose(case, field):
    eligible = [k for k in MENU if case[k]["model_pass"]]
    if not eligible:
        return "raw"
    if field is None:
        return eligible[0]
    best = min(case[k][field] for k in eligible)
    return next(k for k in eligible if case[k][field] <= best + 1e-8)


def analyze(args, row):
    gid = row["id"]
    target, original_topology, _ = load_export(args.direct, gid, "direct")
    raw, _, _ = load_export(args.bounded, gid, "raw")
    arms = study_arms(args)
    case, results = {}, {}
    for key, (study, arm) in arms.items():
        points, topo, signature = load_export(study, gid, arm)
        if topo != original_topology:
            raise ValueError("Candidate edge order differs from direct template")
        result = record(study, gid, arm, args.config_hash, signature)
        results[key] = result
        case[key] = {
            "model_pass": row[key]["model_pass"],
            "program_pass": row[key]["program_pass"],
            "from_raw_mm": float(np.linalg.norm(points - raw, axis=1).mean()),
            "from_shape_mm": float(np.linalg.norm(points - target, axis=1).mean()),
        }
    # Resolve all deployed choices before reading either 3D reference.
    choices = {
        key: choose(case, field)
        for key, field in (
            ("first", None),
            ("nearest_raw", "from_raw_mm"),
            ("nearest_shape", "from_shape_mm"),
        )
    }
    ref = record(args.bounded, gid, "native", args.config_hash)
    reference = None if ref.get("failure") else ref["drape"]["final_mesh"]
    native = read_surface(reference, 10) if reference else None
    cached = {reference: 0.0} if reference else {}
    for k, result in results.items():
        distance = result.get("distance")
        release = (
            None
            if distance is None
            else sum(
                distance[x]["mean_mm"]
                for x in ("candidate_to_reference", "reference_to_candidate")
            )
            / 2
        )
        if release != row[k]["surface_mm"]:
            raise ValueError("Released-surface score and archived candidate disagree")
        case[k]["released_mm"] = release
        case[k]["rerun_mm"] = None
        if release is None or native is None:
            continue
        mesh = result["drape"]["final_mesh"]
        if mesh not in cached:
            candidate = read_surface(mesh, 10)
            cached[mesh] = (
                directed(candidate, native, 20000, 0)["mean_mm"]
                + directed(native, candidate, 20000, 1)["mean_mm"]
            ) / 2
        case[k]["rerun_mm"] = cached[mesh]
    return {"id": gid, "choices": choices, "candidates": case}


def joint(case, k, ref):
    c = case["candidates"]
    baseline, value = c["raw"][ref], c[k][ref]
    return (
        c[k]["program_pass"]
        and value is not None
        and baseline is not None
        and value <= baseline + 1e-6
    )


def summarize(rows, ref):
    out = {}
    for policy in rows[0]["choices"]:
        selected = [r["choices"][policy] for r in rows]
        surface, baseline, missed = [], [], []
        available, attained = 0, 0
        for r, k in zip(rows, selected, strict=True):
            c = r["candidates"]
            winners = [i for i in MENU if joint(r, i, ref)]
            available += bool(winners)
            attained += joint(r, k, ref)
            if c[k][ref] is not None and c["raw"][ref] is not None:
                surface.append(c[k][ref])
                baseline.append(c["raw"][ref])
            if winners and k not in winners:
                missed.append(
                    {
                        "id": r["id"],
                        "selected": k,
                        "eligible_winners": [i for i in winners if c[i]["model_pass"]],
                        "all_winners": winners,
                    }
                )
        out[policy] = {
            "designs": len(rows),
            "any_joint": available,
            "selected_joint": attained,
            "missed": missed,
            "surface_vs_raw": paired(surface, baseline),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in (
        "bounded",
        "uniform",
        "calibrated",
        "direct",
        "expanded",
        "config",
        "out",
    ):
        ap.add_argument("--" + key, required=True, type=Path)
    a = ap.parse_args()
    a.config_hash = hashlib.sha256(a.config.read_bytes()).hexdigest()
    source = json.loads(a.expanded.read_text())["cases"]
    ids = [r["id"] for r in source]
    if (
        len(set(ids)) != 36
        or len(ids) != 36
        or any(
            (study / "ids.txt").read_text().splitlines() != ids
            for study in (a.bounded, a.uniform, a.calibrated, a.direct)
        )
    ):
        raise ValueError("Expected original native 36-design cohort")
    rows = [analyze(a, r) for r in source]
    refs = ("released_mm", "rerun_mm")
    results = {}
    for name, scope in (("all", rows), ("postpilot", rows[3:])):
        complete = [
            r
            for r in scope
            if all(r["candidates"][k][ref] is not None for k in MENU for ref in refs)
        ]
        results[name] = {ref: summarize(scope, ref) for ref in refs}
        if complete:
            results[name + "_complete"] = {
                ref: summarize(complete, ref) for ref in refs
            }
    with a.out.open("x") as f:
        json.dump({"summary": results, "cases": rows}, f, indent=2)


if __name__ == "__main__":
    main()
