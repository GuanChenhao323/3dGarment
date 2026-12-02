"""Compare each prospective repair with both the released artifact and its version-pinned redraft."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_natural_sleeve_redrafts import compare
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from test_transverse_sleeve_tape import released_task


def run(a):
    cases = read(a.study / "registration.json")["cases"]
    scores = table(a.study / "test_scores.csv")
    rows = []
    for rank, c in enumerate(cases, 1):
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        rerun = native_spec(gid, folder, None)
        program = load_garmentcode(rerun)
        with TemporaryDirectory(dir=a.study) as tmp:
            actual, repair, grade = released_task(
                gid, folder, c["truth"], Path(tmp), program_bounds=True
            )
            rows.append(
                dict(
                    rank=rank,
                    ordinal=c["ordinal"],
                    rule="unchanged_program",
                    target="release",
                    edit="",
                    **compare(rerun, actual),
                )
            )
            for rule in ("both", "absolute", "diagonal", "full", "supplied"):
                (r,) = (
                    r for r in scores if r["rule"] == rule and int(r["rank"]) == rank
                )
                choice = float(r["choice"]) if r["choice"] else None
                if grade(choice) != (int(r["repair"]), int(r["edit"])):
                    raise ValueError("Archived CAD grades differ")
                if choice is None:
                    for name in ("release", "program"):
                        rows.append(
                            dict(
                                rank=rank,
                                ordinal=c["ordinal"],
                                rule=rule,
                                target=name,
                                edit=0,
                                contour_upper_mm=None,
                                cap_error_mm=None,
                                lost_joins=None,
                                passed=0,
                                failing_contours="abstained",
                            )
                        )
                    continue
                spec = read(repair(choice))
                for name, target in (("release", actual), ("program", program)):
                    result = compare(spec, target)
                    if name == "release" and int(result["passed"]) != int(r["repair"]):
                        raise ValueError("Direct file score changed")
                    rows.append(
                        dict(
                            rank=rank,
                            ordinal=c["ordinal"],
                            rule=rule,
                            target=name,
                            edit=r["edit"],
                            **result,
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
