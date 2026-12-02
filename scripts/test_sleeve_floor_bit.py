"""Ask one pre-edit floor question only when an executable cap reach spans over 6 mm."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from audit_natural_sleeve_redrafts import compare
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from resolve_plain_sleeve_reach import right_front, table
from sewable.core.pattern import load_garmentcode
from test_transverse_sleeve_tape import released_task


def run(a):
    cases = read(a.study / "registration.json")["cases"]
    scores = table(a.study / "test_scores.csv")
    rows = []
    for rank, c in enumerate(cases, 1):
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        truth = c["truth"]
        program = load_garmentcode(native_spec(gid, folder, None))
        dest = load_garmentcode(native_spec(gid, folder, None, multiplier=1.1))
        for rule in ("diagonal", "supplied"):
            (r,) = (r for r in scores if r["rule"] == rule and int(r["rank"]) == rank)
            choice = float(r["choice"]) if r["choice"] else None
            with TemporaryDirectory(dir=a.study) as td:
                work = Path(td)
                actual, repair, grade = released_task(
                    gid, folder, truth, work, program_bounds=True
                )
                if grade(choice) != (int(r["repair"]), int(r["edit"])):
                    raise ValueError("Prior action changed")
                width = 0.0
                if choice is not None and choice != 1.2:
                    details = edit_file(
                        repair(1.2),
                        work / "trial.json",
                        arm,
                        choice,
                        absolute=True,
                        program_bounds=True,
                    )
                    width = max(
                        (
                            x["interval_mm"][1] - x["interval_mm"][0]
                            for x in details.values()
                            if x["clamped"]
                        ),
                        default=0.0,
                    )
                query = width > 6.0
                answer = None
                if query:
                    reach = right_front(
                        load_garmentcode(native_spec(gid, folder, 1.0)), arm
                    )
                    if reach is not None:
                        answer = abs(reach[0] - 50.0) <= 1e-6
                for policy in ("no_query", "always_floor", "source_bit"):
                    note = query and (
                        policy == "always_floor"
                        or (policy == "source_bit" and answer is True)
                    )
                    stats = dict(native_repair=0, release_repair=0, edit=0)
                    if choice is not None:
                        if note:
                            cut = work / (policy + ".json")
                            edit_file(
                                repair(1.2),
                                cut,
                                arm,
                                choice,
                                absolute=True,
                                program_bounds=True,
                                plain_reach_mm=50,
                            )
                        else:
                            cut = repair(choice)
                        edited = work / (policy + "_edit.json")
                        edit_file(cut, edited, arm, 1.1)
                        s = read(cut)
                        stats = dict(
                            native_repair=int(compare(s, program)["passed"]),
                            release_repair=int(compare(s, actual)["passed"]),
                            edit=int(compare(read(edited), dest)["passed"]),
                        )
                    if policy == "no_query" and (
                        stats["release_repair"],
                        stats["edit"],
                    ) != (int(r["repair"]), int(r["edit"])):
                        raise ValueError("Candidate file replay changed")
                    rows.append(
                        dict(
                            rank=rank,
                            ordinal=c["ordinal"],
                            rule=rule,
                            policy=policy,
                            choice=choice,
                            span_mm=width,
                            trigger=int(query),
                            asked=int(query and policy == "source_bit"),
                            source_floor=int(answer)
                            if query and policy == "source_bit" and answer is not None
                            else None,
                            applied=int(note),
                            **stats,
                            release_joint=stats["release_repair"] * stats["edit"],
                            native_joint=stats["native_repair"] * stats["edit"],
                        )
                    )
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
