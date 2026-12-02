"""Trace the same protected stitches through the three recorded rank-13 histories."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from audit_sleeve_floor_information import ordered
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from test_shared_sleeve_reach_families import save
from transfer_sleeve_witnesses import cap_edges


def run(a):
    family = a.study / "families_f5014ab"
    diag = table(family / "suppressed.csv")
    ranks = sorted(
        {
            int(r["rank"])
            for r in diag
            if r["policy"] == "forced_mm" and r["task"] == "edit" and int(r["lost"])
        }
    )
    rows = []
    for rank in ranks:
        c = read(a.study / "registration.json")["cases"][rank - 1]
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        sid = folder.name
        orig = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
            "design"
        ]["sleeve"]["length"]["v"]
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        info = read(family / f"case_{rank}.json")["summary"]
        low, high = info["low"], info["high"]
        q = c["truth"]
        for idx, k in enumerate((low, (low + high) / 2, high)):

            def draft(f):
                return ordered(
                    native_spec(c["gid"], folder, f, length_multiplier=k / orig)
                )

            with TemporaryDirectory(dir=a.study) as td:
                work = Path(td)

                def file(name, data):
                    p = work / (name + ".json")
                    p.write_text(json.dumps(data))
                    return p

                receipt = file("receipt", draft(1.2))
                exact = file("native", draft(q))
                target = load_garmentcode(draft(1.1 * q))
                row = next(
                    r
                    for r in diag
                    if int(r["rank"]) == rank
                    and int(r["setting"]) == idx
                    and r["task"] == "edit"
                    and r["policy"] == "forced_mm"
                )
                cut = work / "cut.json"
                edit = work / "next.json"
                upper = work / "upper.json"
                edit_file(
                    receipt,
                    cut,
                    arm,
                    q,
                    absolute=True,
                    program_bounds=True,
                    plain_reach_mm=round(float(row["plain_mm"])),
                )
                edit_file(cut, edit, arm, 1.1)
                edit_file(exact, upper, arm, 1.1)
                states = {
                    stage: load_garmentcode(read(path))
                    for stage, path in (
                        ("receipt", receipt),
                        ("correct_repair", exact),
                        ("executed_repair", cut),
                        ("executed_edit", edit),
                        ("edit_from_native", upper),
                    )
                }
                caps = {
                    frozenset(pair) for pair in cap_edges(canonical(target)).values()
                }
                count = 0
                for stitch in target.stitches:
                    left, right = sorted((stitch.a, stitch.b))
                    if frozenset((left, right)) in caps:
                        continue

                    def delta(p):
                        return p.edge(left).length() - p.edge(right).length()

                    if (
                        abs(delta(target)) > 3
                        or abs(delta(states["executed_edit"])) <= 3
                    ):
                        continue
                    count += 1
                    rows.append(
                        dict(
                            rank=rank,
                            setting=idx,
                            left_panel=left[0],
                            left_edge=left[1],
                            right_panel=right[0],
                            right_edge=right[1],
                            correct_edit=delta(target),
                            **{s: delta(p) for s, p in states.items()},
                        )
                    )
                if count != int(row["lost"]):
                    raise ValueError("Failed to reproduce previously lost joins")
    save(a.output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "output"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
