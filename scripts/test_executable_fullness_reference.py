"""Calibrate the field response with simulated candidate cuts drawn from the incoming pattern."""

import argparse
from pathlib import Path
from statistics import mean

from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import candidate_fields, estimate, field, registered_spec
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from run_paired_drape import compute
from score_cap_local_surfaces import case_geometry
from score_continuous_fullness_edits import editing_functions, grade_tasks
from test_fullness_reference_spacing import invert


def run_case(args, garment, view):
    sid = garment.split("__")[-1]
    execute, target, source = editing_functions(args, garment)
    folder = args.out / sid
    folder.mkdir(parents=True, exist_ok=True)
    midpoint_path = folder / (sid + "_specification.json")
    midpoint, _ = execute(1.1)
    registered_spec(midpoint_path, midpoint, create=True)
    if args.prepare_only:
        return

    record = read(args.fields / (sid + ".json"))
    control = read(args.control / (sid + ".json"))
    if record["id"] != garment or control["id"] != garment or source != control["source"]:
        raise ValueError("Evaluation changed garment")
    meshes, points, sites, _, _ = case_geometry(args, garment, view)
    midpoint_meshes = []
    for i in range(2):
        path = folder / str(i) / "result.json"
        stamp = {"cut": digest(midpoint_path), "solver": digest(args.config),
                 "texture": digest(args.texture), "repeat": i}
        if not path.exists():
            save(path, {"protocol": stamp, **compute(midpoint_path, None, path.parent, args)})
        outcome = read(path)
        if outcome["protocol"] != stamp:
            raise ValueError("Changed midpoint simulation")
        if not outcome.get("failure"):
            midpoint_meshes.append(read_surface(Path(outcome["drape"]["final_mesh"]), 10))

    bases = candidate_fields(meshes, points, sites)
    rows = {}
    for library, (probes, first, last) in bases.items():
        def coordinate(mesh):
            result = estimate(first, last, field(probes, mesh))
            return None if result is None else result["projected"]

        # Both endpoints use the same two simulation repeats as the middle knot.
        # The observation itself comes from a single independent target drape.
        endpoints = []
        for name, own in (("repair", 1.), ("keep", 1.2)):
            other = coordinate(meshes[name + str(1-library)])
            endpoints.append(None if other is None else mean([own, other]))
        mid = [coordinate(mesh) for mesh in midpoint_meshes]
        knots = [endpoints[0], mean(mid) if len(mid) == 2 and None not in mid else None, endpoints[1]]
        for ratio in (1.05, 1.15):
            for repeat in range(2):
                key = f"{ratio:.2f}/{repeat}/{library}"
                obs = record["predictions"][key]["projected"]
                if obs != control["rows"][key]["projected"]["estimated"]:
                    raise ValueError("Changed target projection")
                row = rows[key] = {}
                for name, x, y in (("endpoints", endpoints, [1., 1.2]), ("midpoint", knots, [1., 1.1, 1.2])):
                    value = None if None in x else invert(obs, x, y)
                    row[name] = grade_tasks(execute, target, value, ratio)
    if len(rows) != 8:
        raise ValueError("Incomplete candidate field library")
    for ratio in (1.05, 1.15):
        for repeat in range(2):
            prefix = f"{ratio:.2f}/{repeat}/"
            pooled = rows[prefix + "pooled"] = {}
            for name in ("endpoints", "midpoint"):
                values = [rows[prefix + str(j)][name]["estimated"] for j in range(2)]
                pooled[name] = grade_tasks(execute, target, None if None in values else mean(values), ratio)
    return {"id": garment, "source": source, "midpoint": digest(midpoint_path), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "fields", "references", "images", "candidates", "control", "out",
                 "config", "texture", "system-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.idle_card = args.infer_joins = True
    protocol = read(args.fields / "protocol.json")
    views = read(args.images / "summary.json")
    for name, path in (("images", args.images / "summary.json"), ("config", args.config), ("texture", args.texture)):
        if protocol[name] != digest(path):
            raise ValueError("Different observations or simulation settings")
    save(args.out / "protocol.json", {
        "roster": protocol["cases"], "source": digest(Path(__file__)), "control": digest(args.control / "summary.json"),
        "fields": digest(args.fields / "summary.json"), "config": digest(args.config), "texture": digest(args.texture),
        "primary": "complete repair and edit at both unseen settings and both target repeats using pooled predictions",
        "candidate": "two simulations of executable midpoint drawn from the incoming 1.20 cut, matched nominal material",
    })
    results = []
    for garment in protocol["cases"]:
        output = args.out / (garment.split("__")[-1] + ".json")
        if args.prepare_only or not output.exists():
            result = run_case(args, garment, views[garment])
            if result is not None:
                save(output, result)
        if not args.prepare_only:
            results.append(read(output))
    if results:
        summary = {}
        for pooled in (False, True):
            group = summary["pooled" if pooled else "individual"] = {}
            for name in ("endpoints", "midpoint"):
                counts = [sum(row[name]["joint"] for key, row in item["rows"].items()
                              if key.endswith("/pooled") == pooled) for item in results]
                group[name] = {"joint": sum(counts), "per_design": counts,
                               "complete": sum(n == (4 if pooled else 8) for n in counts)}
        save(args.out / "summary.json", summary)
