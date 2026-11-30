"""Trace held-out semantic actions through native repair and editing on identical drape observations."""

import argparse
from itertools import product
from pathlib import Path
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save


def semantic(action):
    return "repair" if action == "staged" else action


def run(a):
    protocol = read(a.study / "protocol.json")
    ids = [gid for gid in protocol["ids"] if gid != protocol["pilot"]]
    keys = {f"{c}/{t}/{i}" for c, t, i in product(("clean", "damaged"), ("release", "plain"), range(2))}
    all_rows = {}
    hashes = {}
    drift = {}
    for gid in ids:
        sid = gid.split("__")[-1]
        fourth = a.study / sid / "summary.json"
        third = a.three / sid / "summary.json"
        s4, s3 = read(fourth), read(third)
        sources = {"old_geometry": a.study / "connected_program_edits" / sid / "previous" / "summary.json",
                   "connected_same_order_rule": a.study / "connected_program_edits" / sid / "midpoint" / "summary.json",
                   "connected": a.study / "segment_program_edits" / sid / "geometric" / "summary.json",
                   "segment_order": a.study / "segment_program_edits" / sid / "segments" / "summary.json"}
        grades = {m: read(p) for m,p in sources.items()}
        for g in [s4, s3, *grades.values()]:
            if g["id"] != gid or set(g["rows"]) != keys:
                raise ValueError("Incomplete paired cases")
        if any(g["pilot_summary"] != digest(fourth) for g in grades.values()):
            raise ValueError("Different action decisions in CAD replay")
        hashes[gid] = {m: digest(p) for m,p in {"three": third, "four": fourth, **sources}.items()}
        drift[gid] = grades["connected"]["source_redraft_max_mm"]
        rows = all_rows[gid] = {}
        for key in sorted(keys):
            four, three = s4["rows"][key], s3["rows"][key]
            if four["truth"] != three["truth"]:
                raise ValueError("Mismatched intent labels")
            truth = four["truth"]
            row = rows[key] = {"truth": truth, "selected": four.get("action"), "three": three["correct"],
                               "three_common": semantic(four.get("without_staged_on_common_support")) == truth and not four.get("duplicate"),
                               "four": four["correct"]}
            for method,g in grades.items():
                outcome = g["rows"][key]
                if outcome["correct"] != four["correct"]:
                    raise ValueError("Replayed action changed")
                row[method] = outcome["joint"]
            r = grades["segment_order"]["rows"][key]
            row.update(repair=bool(r.get("repair", {}).get("pass")), edit=bool(r.get("edit", {}).get("pass")),
                       relative_edit_mm=r.get("edit_motion_max_mm"))

    def aggregate(rows):
        summary = {}
        for m in ("three", "three_common", "four", "old_geometry", "connected_same_order_rule", "connected", "segment_order", "repair", "edit"):
            counts = [sum(v[m] for v in design.values()) for design in rows.values()]
            summary[m] = {"passes": sum(counts), "complete_designs": sum(c == len(design) for c,design in zip(counts,rows.values()))}
        return summary

    strata = {t: aggregate({g: {k:v for k,v in r.items() if k.split("/")[1] == t} for g,r in all_rows.items()})
              for t in ("plain", "release")}
    save(a.out, {"ids": ids, "excluded_pilot": protocol["pilot"], "hashes": hashes,
         "scorer": digest(Path(__file__)), "summary": aggregate(all_rows), "by_target": strata,
         "release_to_redraft_mm": drift, "rows": all_rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "three", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    run(parser.parse_args())
