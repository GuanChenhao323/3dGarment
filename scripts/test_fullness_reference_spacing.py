"""Test whether a known midpoint drape reduces geometric error between reference settings."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from score_continuous_fullness_edits import editing_functions, grade_tasks


def invert(observation, knots, ratios):
    if any(b <= a for a, b in zip(knots, knots[1:])):
        return None
    return float(np.interp(observation, knots, ratios))


def run_case(args, garment):
    sid = garment.split("__")[-1]
    projections_file = args.fields / (sid + ".json")
    archived = read(projections_file)
    previous = read(args.control / (sid + ".json"))
    execute, target, source = editing_functions(args, garment)
    if archived["id"] != garment or previous["id"] != garment or previous["cut"] != source:
        raise ValueError("Different source garments in paired comparison")
    values = archived["predictions"]

    def observation(ratio, target_repeat, library):
        return values[f"{ratio:.2f}/{target_repeat}/{library}"]["projected"]

    rows = {}
    for repeat in range(2):
        for ratio in (1.05, 1.15):
            estimates = {}
            for library in range(2):
                observed = observation(ratio, repeat, library)
                reference = [mean(observation(x, i, library) for i in range(2))
                             for x in (1., 1.1, 1.2)]
                estimates[library] = {
                    "projected": observed,
                    "native_endpoints": invert(observed, reference[::2], [1., 1.2]),
                    "native_midpoint": invert(observed, reference, [1., 1.1, 1.2]),
                }
            for library, methods in estimates.items():
                key = f"{ratio:.2f}/{repeat}/{library}"
                graded = {m: grade_tasks(execute, target, v, ratio) for m, v in methods.items()}
                if graded["projected"] != previous["rows"][key]["projected"]:
                    raise ValueError("Existing flat control failed exact replay")
                rows[key] = graded
            pooled = {}
            for method in estimates[0]:
                trials = [v[method] for v in estimates.values()]
                value = None if None in trials else mean(trials)
                pooled[method] = grade_tasks(execute, target, value, ratio)
            rows[f"{ratio:.2f}/{repeat}/pooled"] = pooled
    return {"id": garment, "source": source, "projections": digest(projections_file), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "references", "fields", "control", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    cases = read(args.fields / "protocol.json")["cases"]
    save(args.out / "protocol.json", {
        "source": digest(Path(__file__)), "editor": digest(Path(__file__).with_name("score_continuous_fullness_edits.py")),
        "cases": cases, "control": digest(args.control / "summary.json"),
        "calibration": [1., 1.1, 1.2], "test": [1.05, 1.15],
        "rule": "invert mean native reference coordinates along the frozen field axis; require ordered knots; clip outside range",
        "primary": "both CAD tasks within 3 mm and all guarded joins retained, on both target settings and repeats",
        "pooled": "average independent library predictions for the same observed drape",
    })
    results = []
    for garment in cases:
        path = args.out / (garment.split("__")[-1] + ".json")
        if not path.exists():
            save(path, run_case(args, garment))
        results.append(read(path))
    summary = {}
    for pooled in (False, True):
        group = summary["pooled" if pooled else "individual"] = {}
        for method in ("projected", "native_endpoints", "native_midpoint"):
            counts, errors, total = [], [], 0
            for item in results:
                subset = [(float(k.split("/")[0]), r[method]) for k, r in item["rows"].items()
                          if k.endswith("/pooled") == pooled]
                total += len(subset)
                counts.append(sum(row["joint"] for _, row in subset))
                errors.extend(abs(ratio - row["estimated"]) for ratio, row in subset if row["estimated"] is not None)
            group[method] = {"joint": sum(counts), "total": total, "per_design": counts,
                             "complete": sum(n == (4 if pooled else 8) for n in counts),
                             "available": len(errors), "mae": mean(errors) if errors else None}
    save(args.out / "summary.json", summary)
