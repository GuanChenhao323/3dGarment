"""Replay the user-facing archive tool against the four-receipt grades on a fixed roster."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from archived_sleeve_ratio import encode, repair
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut

from sewable.core.pattern import load_garmentcode


def run(a):
    with a.grades.open(newline="") as f:
        lookup = {
            (r.get("block", "official"), int(r["rank"]), r["view"]): r
            for r in csv.DictReader(f)
            if r["method"] == "compatible_center" and r["bits"] == "3"
        }
    if a.official:
        roster = [
            ("official", i, c["gid"])
            for i, c in enumerate(read(a.study / "registration.json")["cases"], 1)
        ]
        views = ("released", "native_intact", "excess", "equalized")
    else:
        roster = [
            (c["block"], c["rank"], c["gid"])
            for c in read(a.study / "protocol.json")["cases"].values()
        ]
        views = ("archived", "redraft", "received", "equalized")
    if len(roster) != (24 if a.official else 43) or len(lookup) != 4 * len(roster):
        raise ValueError("Wrong issued grades")
    rows = []
    for block, rank, gid in roster:
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        src = folder / (sid + "_specification.json")
        code = encode(src)
        truth = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
            "design"
        ]["sleeve"]["connect_ruffle"]["v"]
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        now = load_garmentcode(read(src))
        future = load_garmentcode(native_spec(gid, folder, truth * 1.1))
        for view, factor in zip(views, ("source", None, 1.2, 1.0), strict=True):
            with TemporaryDirectory(dir=a.output.parent) as tmp:
                w = Path(tmp)
                received = src
                if factor != "source":
                    received = w / "incoming.json"
                    received.write_text(json.dumps(native_spec(gid, folder, factor)))
                result = w / "cut.json"
                choice = repair(received, code, arm, result)
                if choice is None and digest(result) != digest(received):
                    raise ValueError("Retained cut changed bytes")
                edit = w / "edit.json"
                edit_file(result, edit, arm, 1.1)
                first = passes_cut(read(result), now)
                second = passes_cut(read(edit), future)
                ref = lookup[block, rank, view]
                expected = float(ref["choice"]) if ref["choice"] else None
                if (choice, first, second) != (
                    expected,
                    int(ref["repair"]),
                    int(ref["edit"]),
                ):
                    raise ValueError(
                        f"Archive tool disagrees for {block} {rank} {view}"
                    )
                rows.append(
                    {
                        "block": block,
                        "rank": rank,
                        "view": view,
                        "symbol": code,
                        "choice": choice,
                        "repair": first,
                        "edit": second,
                        "joint": first * second,
                    }
                )
    save(a.output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "grades", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--official", action="store_true")
    run(p.parse_args())
