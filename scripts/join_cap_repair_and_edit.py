"""Pair preservation on repair and native-reference editing of the same two observed drafts."""

import argparse
from collections import Counter
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def run(a):
    repair, edit = read(a.repair / "registration.json"), read(a.edit / "protocol.json")
    if (repair["model"], repair["test"], repair["cohort"]) != (edit["model"], edit["decisions"], edit["inputs"]):
        raise ValueError("Model, decisions or native donor registry differs")
    anchor = read(a.repair / "summary.json")
    edits = read(a.edit / "summary.json")
    files = {f.name for f in a.repair.glob("rand*.json")}
    if files != {f.name for f in a.edit.glob("rand*.json")} or len(files) != edits["pairs"]:
        raise ValueError("Incomplete pair roster")
    results = {}
    for rm, em in (("mid", "placement_mid"), ("both", "placement")):
        totals, cases = Counter(), {}
        for name in sorted(files):
            r, e = read(a.repair / name), read(a.edit / name)
            if r["id"] != e["id"]:
                raise ValueError("Different pair")
            original, damage = r["arms"][rm]
            repaired = (original["max_move"] <= 1e-6 and 0 < damage["broken"] == damage["recovered"]
                        and not damage["lost"] and not damage["untouched"])
            totals["repair_complete_full_roster"] += int(repaired)
            if "excluded" in e:
                continue
            histories = [q[em] for q in e["histories"].values()]
            edited = all(q["target_all_3mm"] and not q["other_missing"] and
                         not q["unchanged_moved"] for q in histories)
            totals["eligible"] += 1
            totals["repair"] += int(repaired)
            totals["edit"] += int(edited)
            totals["joint"] += int(repaired and edited)
            cases[r["id"]] = {"repair": repaired, "edit": edited}
        if (totals["repair_complete_full_roster"] != anchor[rm]["strict"]
                or totals["edit"] != edits["outcomes"][em]["both_preserved"]):
            raise ValueError("Published strict endpoints did not replay")
        results[em] = {"counts": totals, "cases": cases}
    record_json(a.out, {"source": digest(Path(__file__)), "repair": digest(a.repair / "summary.json"),
                        "edits": digest(a.edit / "summary.json"), "methods": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("repair", "edit", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    run(p.parse_args())
