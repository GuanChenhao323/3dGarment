"""Infer continuous waist-width correction from one hem measurement, without a supplied fault size."""

import argparse
from pathlib import Path

import numpy as np

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from sewable.core.pattern import load_garmentcode
from test_skirt_boundary_evidence import change_width, grade, interfaces, open_length


def replay_cases(folders):
    cases = {}
    for folder in folders:
        protocol = read(folder / "protocol.json")
        if not protocol["hem"] or not protocol["canonical"]:
            raise ValueError("Expected welded, separated boundary components")
        for gid in protocol["ids"]:
            if gid in cases:
                raise ValueError("A design occurs twice")
            record = read(folder / (gid.split("__")[-1]+".json"))
            if record["id"] != gid:
                raise ValueError("Roster and trace disagree")
            cases[gid] = record
    return cases


def observed(case):
    loops = case["boundary_components"]
    return loops[0]["length_mm"] if loops and loops[0]["simple"] else None


def study(args):
    calibration = replay_cases(args.calibration)
    test = replay_cases(args.test)
    if calibration.keys() & test.keys():
        raise ValueError("Calibration overlaps evaluation")
    references = [(observed(c), c["rows"]["intact"]["skirt_boundary_mm"]["keep"]) for c in calibration.values()
                  if observed(c) is not None]
    scale = float(np.median([hem/rest for hem, rest in references]))
    tolerance = max(abs(hem/scale-rest) for hem, rest in references)
    faults = [0., .05, .10, .17, .27]
    save(args.out/"protocol.json", {"source": digest(Path(__file__)), "calibration": list(calibration), "test": list(test),
         "usable_calibration": len(references), "scale": scale, "tolerance_mm": tolerance, "faults": faults,
         "endpoint": "correct keep or undo; repaired and +10% edited complete pattern within 3 mm with guarded joins"})
    summary = {}
    for gid, case in test.items():
        folder = args.dataset.joinpath(*gid.split("__"))
        path = folder / (folder.name+"_specification.json")
        if digest(path) != case["source"]:
            raise ValueError("Incoming native source changed")
        spec = read(path)
        raw = load_garmentcode(spec)
        links = interfaces(raw)
        target = load_garmentcode(native_spec(gid, folder, None, skirt_multiplier=1.1))
        hem = observed(case)
        trace = []
        for fault in faults:
            incoming = change_width(raw, links, 1+fault)
            total = sum(incoming.edge(s).length() for s, _ in links.values())
            band = sum(incoming.edge(t).length() for _, t in links.values())
            excess = open_length(incoming, skirts_only=True)
            factors = {"keep": 1., "equal": min(1., band/total), "supplied": 1/(1+fault)}
            if hem is not None:
                diff = excess - hem/scale
                factors["continuous"] = max(0., 1.-max(0., excess-hem)/total)
                factors["calibrated"] = max(0., 1.-diff/total) if diff > tolerance else 1.
            for rule in ("keep", "equal", "continuous", "calibrated", "supplied"):
                stats = summary.setdefault(rule, {}).setdefault(str(fault), {"n": 0, "action": 0, "joint": 0})
                stats["n"] += 1
                factor = factors.get(rule)
                row = {"fault": fault, "rule": rule, "factor": factor}
                trace.append(row)
                if factor is None or factor <= 0:
                    continue
                shape = change_width(incoming, links, factor)
                repair = grade(native_edges(spec, shape)[0], raw, links, canonical=True)
                edit = grade(native_edges(spec, change_width(shape, links, 1.1))[0], target, links, canonical=True)
                correct = (factor < 1.-1e-9) == (fault > 0)
                joint = correct and repair["pass"] and edit["pass"]
                row.update(action=correct, joint=joint, repair=repair, edit=edit)
                stats["action"] += int(correct)
                stats["joint"] += int(joint)
        save(args.out/(folder.name+".json"), {"id": gid, "observations": trace})
    save(args.out/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("calibration", "test"):
        parser.add_argument("--"+name, nargs="+", type=Path, required=True)
    study(parser.parse_args())
