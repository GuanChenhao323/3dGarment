"""Compare direct and staged CAD orders while keeping the four-action drape observation fixed."""

import argparse
from functools import lru_cache
from pathlib import Path

import yaml
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from resolve_sleeve_from_drape import construction_outputs, save
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure


def case(a, gid):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    filename = sid + "_specification.json"
    study = a.study / sid
    actions = read(study / "summary.json")
    previous = read(a.study / "segment_program_edits" / sid / "segments" / "summary.json")
    if previous["pilot_summary"] != digest(study / "summary.json"):
        raise ValueError("Changed surface observation")
    arm = 10 * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())["body"]["arm_length"]

    @lru_cache(None)
    def target(kind, edit):
        if kind == "release" and not edit:
            return load_garmentcode(folder / filename)
        return load_garmentcode(native_spec(gid, folder, 1. if kind == "plain" else None, multiplier=1.1 if edit else 1.))

    @lru_cache(None)
    def emit(condition, repeat, choice, surface_order):
        work = study / "candidates" / condition / repeat
        specs = {k: read(work / k / filename) for k in ("keep", "repair", "reduce", "staged")}
        repair, edit, detail = construction_outputs(specs, choice, arm, 1.1, whole_opening="midpoint",
             segment_order=not surface_order, surface_order=surface_order)
        return repair, edit, detail["cad_action"]

    rows = {}
    for key, observation in actions["rows"].items():
        condition, kind, repeat = key.split("/")
        archived = previous["rows"][key]
        row = rows[key] = {"correct": observation["correct"]}
        if not observation.get("action") or observation.get("duplicate"):
            continue
        selected = observation["action"]
        decision = read(study / "queries" / key / "decision.json")
        if decision["action"] != selected:
            raise ValueError("Surface decision mismatch")
        for action, artifact in decision["candidates"].items():
            if digest(study / "candidates" / condition / repeat / action / filename) != artifact["pattern"]:
                raise ValueError("Changed simulated candidate")
        policies = {"segment": (selected, False), "surface": (selected, True)}
        if selected in ("repair", "staged"):
            policies.update(direct=("repair", True), staged=("staged", True))
        for label, (choice, use_surface) in policies.items():
            repair, edit, applied = emit(condition, repeat, choice, use_surface)
            r = row[label] = {"applied": applied}
            for t, spec in (("repair", repair), ("edit", edit)):
                native = target(kind, t == "edit")
                geometry = measure(spec, native, 1.)
                boundary = max_difference(load_garmentcode(spec), native)
                r[t] = {**geometry, "max_boundary_mm": boundary, "pass": bool(geometry["cap_and_joins"] and boundary <= 3.)}
            r["pass"] = bool(r["repair"]["pass"] and r["edit"]["pass"] and observation["correct"])
        if any(row["segment"][t] != archived[t] for t in ("repair", "edit")) or row["segment"]["pass"] != archived["joint"]:
            raise ValueError("Existing end-to-end CAD result failed exact replay")
        row["order_oracle"] = any(r["pass"] for k,r in row.items() if k in policies)
    return {"id": gid, "surface": digest(study / "summary.json"), "control": digest(a.study / "segment_program_edits" / sid / "segments" / "summary.json"), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "dataset", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args()
    meta = read(args.study / "protocol.json")
    ids = [g for g in meta["ids"] if g != meta["pilot"]]
    save(args.out / "protocol.json", {"scorer": digest(Path(__file__)), "ids": ids, "study": digest(args.study / "protocol.json"),
         "primary": "correct semantic action plus the native outline, cap and guard endpoint on repair and edit in all eight queries",
         "control": "same observation and semantic action; compare CAD order chosen by segment geometry, surface, and best of both orders"})
    results = []
    for gid in ids:
        p = args.out / (gid.split("__")[-1] + ".json")
        if not p.exists():
            save(p, case(args, gid))
        results.append(read(p))
    summary = {}
    for policy in ("segment", "surface", "order_oracle"):
        counts = [sum((r.get("order_oracle", False) if policy == "order_oracle" else r.get(policy, {}).get("pass", False))
                      for r in item["rows"].values()) for item in results]
        summary[policy] = {"joint": sum(counts), "complete": counts.count(8), "per_design": counts}
    save(args.out / "summary.json", summary)
