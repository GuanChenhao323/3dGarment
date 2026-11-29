"""Compare actual selected native cuts and their subsequent edits to paired program redrafts."""

import argparse
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from replay_native_gather_edits import topology
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure


def peak(displacement):
    return float(np.linalg.norm(displacement, axis=1).max())


def grade(folder, gid, dataset):
    sid = gid.split("__")[-1]
    source = dataset.joinpath(*gid.split("__"))
    filename = sid + "_specification.json"
    flat = read(folder / "flat.json")
    summary = read(folder / "summary.json")
    if gid != summary["id"] or gid != flat["id"] or digest(source / filename) != flat["release_spec"]:
        raise ValueError("Frozen pilot and native release differ")
    release = load_garmentcode(source / filename)
    signature = topology(release)
    targets = {}
    for name, factor in (("release", None), ("plain", 1.)):
        original, edited = [load_garmentcode(native_spec(gid, source, factor, multiplier=m)) for m in (1., 1.1)]
        if any(topology(p) != signature for p in (original, edited)):
            raise ValueError("Parameter edit changed indexed boundary or stitch topology")
        targets[name] = (release if name == "release" else original, original, edited)
    rows = {}
    for key, prior in summary["rows"].items():
        condition, target, repeat = key.split("/")
        row = rows[key] = {"correct": prior["correct"], "joint": False}
        if not prior.get("action") or prior.get("duplicate"):
            continue
        query = folder / "queries" / condition / target / repeat
        decision = read(query / "decision.json")
        if decision["action"] != prior["action"] or decision["edit_factor"] != 1.1:
            raise ValueError("Archived action or requested factor differs")
        target_repair, program_base, target_edit = targets[target]
        cuts = []
        for task, ref in (("repair", target_repair), ("edit", target_edit)):
            path = query / task / filename
            if digest(path) != decision[task + "_sha256"]:
                raise ValueError("Exported cut hash differs from the original decision")
            spec = read(path)
            cut = load_garmentcode(spec)
            if topology(cut) != signature:
                raise ValueError("Export changed indexed boundary or stitch topology")
            cuts.append(samples(cut))
            err = measure(spec, ref, 1.)
            err["max_boundary_mm"] = peak(cuts[-1] - samples(ref))
            err["pass"] = err["cap_and_joins"] and err["max_boundary_mm"] <= 3.
            row[task] = err
        expected = flat["grades"][condition + "/" + decision["action"]][target]["boundary_mm"]
        if not np.isclose(row["repair"]["max_boundary_mm"], expected, atol=1e-5, rtol=0):
            raise ValueError("Independent redraft changed the archived repair target")
        # Subtract paired motions to isolate edit behavior from any initial repair error.
        motion = (cuts[1] - cuts[0]) - (samples(target_edit) - samples(program_base))
        row.update(action=decision["action"], edit_motion_max_mm=peak(motion),
                   joint=row["correct"] and row["repair"]["pass"] and row["edit"]["pass"])
    return {"id": gid, "pilot_summary": digest(folder / "summary.json"),
            "source_redraft_max_mm": peak(samples(targets["release"][1]) - samples(release)),
            "joint": sum(r["joint"] for r in rows.values()), "queries": len(rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "dataset", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    registration = read(args.study / "protocol.json")
    gid = registration["pilot"]
    result = grade(args.study / gid.split("__")[-1], gid, args.dataset)
    args.out.mkdir(parents=True, exist_ok=True)
    record_json(args.out / "summary.json", dict(result, study=digest(args.study / "protocol.json"),
                scorer=digest(Path(__file__)), draft_source=digest(Path(__file__).with_name("estimate_cap_fullness_from_surface.py"))))
