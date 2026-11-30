"""Use independently simulated hems to interpret a requested tape measurement."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from test_selective_skirt_measurement import choose_lower


def valid(record):
    d = record.get("drape", {})
    return d.get("static") and d.get("self_collisions") == 0 and d.get("body_collisions") == 0


def run(study, out):
    targets = study / "targets"
    selective = study / "selective"
    ids = read(targets / "protocol.json")["ids"]
    reg = read(selective / "protocol.json")
    if reg["ids"] != ids or reg["targets"] != digest(targets / "protocol.json"):
        raise ValueError("Selection decisions belong to different targets")
    libraries = [study / name for name in ("ref_0", "ref_15")]
    for lib, front, tag in zip(libraries, ("front_0", "front_15"), ("soft", "stiff")):
        view = study / front / "protocol.json"
        if (read(lib / "protocol.json")["study"] != reg["targets"]
                or read(view)["study"] != digest(lib / "protocol.json") or digest(view) != reg[tag]):
            raise ValueError("Mismatched executable candidate library")
    save(out / "protocol.json", {"ids": ids, "source": digest(Path(__file__)),
         "selection": digest(selective / "protocol.json"), "candidate_libraries": [digest(p / "protocol.json") for p in libraries],
         "primary": "reuse frozen frontal unanimity; on request minimize mean absolute rounded tape discrepancy across stiffnesses 1 and 500",
         "sensitivity": "displace rounded target tape by plus or minus 10 mm; no retuning"})
    all_rows = []
    for gid in ids:
        sid = gid.split("__")[-1]
        trace = read(targets / sid / "trace.json")
        selection = read(selective / (sid + ".json"))
        if selection["id"] != gid:
            raise ValueError("Mismatched selection trace")
        lengths = {arm: [] for arm in ("keep", "undo")}
        clean = True
        for lib in libraries:
            refs = read(lib / sid / "scores.json")["candidates"]
            for arm, values in lengths.items():
                record = read(lib / sid / arm / "result.json")
                if record["stamp"]["cut"] != digest(libraries[0] / sid / arm / (sid + "_specification.json")):
                    raise ValueError("Executable cut changed across materials")
                values.append(refs[arm]["length_mm"] if refs[arm] else None)
                clean = clean and bool(valid(record))
        donor = []
        for old, obs in zip(selection["rows"], trace["observations"], strict=True):
            truth, rep = obs["truth"], obs["repeat"]
            if (truth, rep) != (old["truth"], old["repeat"]):
                raise ValueError("Mismatched observations")
            measured = old["rounded_mm"]
            choices = {}
            for bias in (0, -10, 10):
                measured_choice = None
                if measured is not None and all(None not in pair for pair in lengths.values()):
                    measured_choice = choose_lower({arm: sum(abs(measured + bias - x) for x in vals)
                                                    for arm, vals in lengths.items()})
                if bias == 0:
                    choices["always_draped"] = measured_choice
                choices[f"selective_{bias}"] = measured_choice if old["request"] else old["choices"]["unanimous_only"]
            target = read(targets / sid / truth / str(rep) / "result.json")
            donor.append({"truth": truth, "repeat": rep, "request": old["request"], "rounded_mm": measured,
                          "strict": bool(valid(target)) and clean, "choices": choices,
                          "joint": {k: v == truth and obs["supplied_joint"] for k, v in choices.items()}})
        save(out / (sid + ".json"), {"id": gid, "draped_mm": lengths, "rows": donor})
        all_rows.extend(donor)
    save(out / "summary.json", {"designs": len(ids), "observations": len(all_rows),
         "requested": sum(r["request"] for r in all_rows), "strict_eligible": sum(r["strict"] for r in all_rows),
         "joint": {k: sum(r["joint"][k] for r in all_rows) for k in all_rows[0]["joint"]},
         "strict_joint": sum(r["joint"]["selective_0"] and r["strict"] for r in all_rows)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.study, args.out)
