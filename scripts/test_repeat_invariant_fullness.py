"""Estimate fullness after removing field changes seen between simulations of an unchanged cut."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import INTERIOR, candidate_fields, estimate, field
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from score_cap_local_surfaces import case_geometry
from score_continuous_fullness_edits import editing_functions, grade_tasks


def axes(low, high):
    """Fit the repeat-mean slope, then remove the two within-action differences."""
    first, last = np.mean(low, axis=0), np.mean(high, axis=0)
    axis = last - first
    noise = np.column_stack((low[0] - low[1], high[0] - high[1]))
    nuisance = noise @ np.linalg.lstsq(noise, axis, rcond=None)[0]
    return first, axis, axis - nuisance


def project(obs, start, axis):
    norm = axis @ axis
    if norm <= 1e-9:
        return None
    return 1. + .2 * float(np.clip((obs - start) @ axis / norm, 0., 1.))


def observations(args, gid, meshes, ratios):
    sid = gid.split("__")[-1]
    for ratio in ratios:
        for repeat in range(2):
            if ratio in (1., 1.2):
                yield ratio, repeat, meshes[("plain" if ratio == 1. else "gather") + str(repeat)]
            else:
                folder = args.fields / "targets" / sid / f"{ratio:.2f}"
                item = read(folder / str(repeat) / "result.json")
                stamp = {"id": gid, "ratio": ratio, "repeat": repeat, "config": digest(args.config),
                         "texture": digest(args.texture), "spec": digest(folder / (sid + "_specification.json"))}
                if item["protocol"] != stamp or item.get("failure"):
                    raise ValueError("Incomplete or changed archived target")
                yield ratio, repeat, read_surface(Path(item["drape"]["final_mesh"]), 10)


def case(args, gid, view, ratios):
    sid = gid.split("__")[-1]
    execute, target, source_hash = editing_functions(args, gid)
    meshes, points, sites, _, _ = case_geometry(args, gid, view)
    frozen = read(args.fields / (sid + ".json"))
    if frozen["id"] != gid:
        raise ValueError("Changed projection control")
    rows, retained = {}, {}
    targets = list(observations(args, gid, meshes, ratios))
    for library, (probes, lo, hi) in candidate_fields(meshes, points, sites).items():
        other = str(1 - library)
        start, axis, clean = axes((lo, field(probes, meshes["repair" + other])),
                                  (hi, field(probes, meshes["keep" + other])))
        retained[library] = float(clean @ clean / (axis @ axis)) if axis @ axis > 1e-9 else None
        for ratio, repeat, mesh in targets:
            key = f"{ratio:.2f}/{repeat}/{library}"
            obs = field(probes, mesh)
            raw = estimate(lo, hi, obs)
            if raw != frozen["predictions"][key]:
                raise ValueError("Archived target field failed exact replay")
            rows[key] = {"projected": raw["projected"], "mean_field": project(obs, start, axis),
                         "repeat_invariant": project(obs, start, clean)}
    graded = {}
    for ratio, repeat, _ in targets:
        key = f"{ratio:.2f}/{repeat}"
        row = graded[key] = {}
        for method in ("projected", "mean_field", "repeat_invariant"):
            values = [rows[f"{key}/{j}"][method] for j in range(2)]
            value = None if None in values else mean(values)
            row[method] = grade_tasks(execute, target, value, ratio)
    return {"id": gid, "source": source_hash, "axis_energy_fraction": retained, "estimates": rows, "rows": graded}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "fields", "references", "candidates", "images", "config", "texture", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, help="Exclude these registered development designs")
    args = parser.parse_args()
    args.infer_joins = True
    protocol = read(args.fields / "protocol.json")
    for key, path in (("images", args.images / "summary.json"), ("config", args.config), ("texture", args.texture)):
        if digest(path) != protocol[key]:
            raise ValueError("Source measurement changed")
    excluded = set(read(args.exclude)["cases"]) if args.exclude else set()
    if not excluded.issubset(protocol["cases"]):
        raise ValueError("Invalid exclusion roster")
    ids = [gid for gid in protocol["cases"] if gid not in excluded]
    ratios = tuple(protocol["ratios"]) or (1., 1.2)
    if ratios not in (INTERIOR, (1., 1.2)):
        raise ValueError("Unexpected target roster")
    views = read(args.images / "summary.json")
    save(args.out / "protocol.json", {"source": digest(Path(__file__)), "fields": digest(args.fields / "summary.json"),
         "editor": digest(Path(__file__).with_name("score_continuous_fullness_edits.py")),
         "ids": ids, "ratios": list(ratios), "exclusions": sorted(excluded),
         "rule": "project each candidate endpoint field onto the complement of its two within-action repeat differences",
         "primary": "all observed settings and both target repeats pass both native CAD tasks after pooling two probe libraries"})
    results = []
    for gid in ids:
        dest = args.out / (gid.split("__")[-1] + ".json")
        if not dest.exists():
            save(dest, case(args, gid, views[gid], ratios))
        results.append(read(dest))
    summary = {}
    for method in ("projected", "mean_field", "repeat_invariant"):
        counts, errors = [], []
        for result in results:
            counts.append(sum(row[method]["joint"] for row in result["rows"].values()))
            errors.extend(abs(row[method]["estimated"] - float(key.split("/")[0]))
                          for key, row in result["rows"].items() if row[method]["estimated"] is not None)
        summary[method] = {"joint": sum(counts), "per_design": counts, "evaluated": len(errors),
                           "mae": mean(errors) if errors else None, "complete": counts.count(2 * len(ratios))}
    save(args.out / "summary.json", summary)
