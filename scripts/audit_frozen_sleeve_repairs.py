"""Separate supervision rounding and inverse editing from native-to-release discrepancies."""

import argparse
import csv
from pathlib import Path

from audit_natural_sleeve_redrafts import compare
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from measure_front_edit_disagreement import file_functions
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode


def run(a):
    proto = read(a.study / "protocol.json")
    teachers = {
        (r["block"], int(r["rank"])): r
        for r in table(a.study / "teacher.csv")
        if r["method"] == "strict"
    }
    if len(teachers) != 8 or len(proto["cases"]) != 8:
        raise ValueError("Unexpected roster")
    rows = []
    for rec in proto["cases"].values():
        block, rank, gid = (rec[k] for k in ("block", "rank", "gid"))
        row = teachers[block, rank]
        a.fields = a.root / (
            "field_interior_replay"
            if block == "original"
            else "midpoint_replication/fields"
        )
        a.references = a.root / "references"
        outputs, _ = file_functions(a, gid)
        folder = a.dataset.joinpath(*gid.split("__"))
        published = load_garmentcode(
            read(folder / (folder.name + "_specification.json"))
        )
        redraft = native_spec(gid, folder, None)
        native = load_garmentcode(redraft)
        cut, _ = outputs(float(row["choice"]))
        exact, _ = outputs(float(row["truth"]))
        for k, spec, target in (
            ("teacher_to_release", cut, published),
            ("teacher_to_redraft", cut, native),
            ("exact_to_redraft", exact, native),
            ("redraft_to_release", redraft, published),
        ):
            score = compare(spec, target)
            if k == "teacher_to_release" and int(score["passed"]) != int(row["repair"]):
                raise ValueError("Prior repair grade changed")
            rows.append(dict(block=block, rank=rank, comparison=k, **score))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "study", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
