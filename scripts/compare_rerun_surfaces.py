"""Re-evaluate fixed candidate choices against an independent simulation of each source pattern."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_drape_surfaces import directed, read_surface
from evaluate_visual_repair_selection import candidate_coverage
from score_drape_cohort import paired


def compare_surfaces(study, gid, records):
    sid = gid.split("__")[-1]
    folder = study / "simulations" / sid
    meshes = {}
    for name in ("native", "raw", "model", "length"):
        record = json.loads((folder / name / "result.json").read_text())
        if (record["protocol"]["id"], record["protocol"]["arm"]) != (gid, name):
            raise ValueError("Native comparison does not match garment and method")
        if record.get("failure"):
            raise ValueError("A previously evaluable surface is unavailable")
        meshes[name] = record["drape"]["final_mesh"]
        if name != "native":
            released = record["distance"]
            stored = np.mean(
                [
                    released[k]["mean_mm"]
                    for k in ("candidate_to_reference", "reference_to_candidate")
                ]
            )
            if abs(stored - records[name]["surface_mm"]) > 1e-9:
                raise ValueError("Published-surface baseline changed")
    native = read_surface(meshes["native"], 10)
    result = {}
    cached = {meshes["native"]: 0.0}
    for name in ("raw", "model", "length"):
        path = meshes[name]
        if path not in cached:
            candidate = read_surface(path, 10)
            forward = directed(candidate, native, 20000, 0)
            reverse = directed(native, candidate, 20000, 1)
            cached[path] = (forward["mean_mm"] + reverse["mean_mm"]) / 2
        result[name] = cached[path]
    return result


def summarize(cases, surfaces):
    summary = {}
    for name in cases[0]["policies"]:
        selected = [r["policies"][name] for r in cases]
        actual = [
            surfaces[r["id"]][p["selected"]]
            for r, p in zip(cases, selected, strict=True)
        ]
        raw = [surfaces[r["id"]]["raw"] for r in cases]
        checks = [
            surfaces[r["id"]][r["policies"]["checks_only"]["selected"]] for r in cases
        ]
        summary[name] = {
            "surface_vs_raw": paired(actual, raw),
            "surface_vs_checks_only": paired(actual, checks),
            "program_pass_and_surface_no_worse": sum(
                p["program_pass"] and a <= b + 1e-6
                for p, a, b in zip(selected, actual, raw, strict=True)
            ),
        }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument(
        "--policy", nargs=2, action="append", metavar=("NAME", "JSON"), required=True
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    inputs = {name: json.loads(Path(path).read_text()) for name, path in args.policy}
    if len(inputs) != len(args.policy):
        raise ValueError("Repeated policy set")
    by_id = {}
    summaries = {}
    roster = (args.study / "ids.txt").read_text().splitlines()
    if len(set(roster)) != 36 or len(roster) != 36:
        raise ValueError("Unexpected cohort")
    expected = None
    for name, data in inputs.items():
        cases = data["cases"]
        ids = [r["id"] for r in cases]
        if expected is None:
            expected = ids
        if (
            not ids
            or ids != expected
            or ids != [gid for gid in roster[3:] if gid in ids]
            or data["complete"] != len(ids)
            or data["designs"] != 33
        ):
            raise ValueError("Mismatched evaluation roster")
        for r in cases:
            if r["id"] not in by_id:
                by_id[r["id"]] = compare_surfaces(args.study, r["id"], r["policies"])
        summaries[name] = summarize(cases, by_id)
    with args.out.open("x") as f:
        json.dump(
            {
                "candidate_distances_mm": by_id,
                "summary": summaries,
                "candidate_coverage": candidate_coverage(cases, by_id),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
