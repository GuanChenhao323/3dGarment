"""Compare exact author coefficients against inferred ones on identical CAD criteria."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_plain_sleeve_reach import table
from test_shared_sleeve_reach_families import save
from test_three_sleeve_actions import measure
from test_transverse_sleeve_tape import released_task

from sewable.core.pattern import load_garmentcode


def run(a):
    reg = read(a.study / "registration.json")["cases"]
    supplied = {
        int(r["rank"]): r
        for r in table(a.study / "test_scores.csv")
        if r["rule"] == "supplied"
    }
    diag = {
        int(r["rank"]): r
        for r in table(a.scores)
        if r["mode"] == "paired_offset_and_exact"
    }
    if set(supplied) != set(diag) or len(supplied) != len(reg):
        raise ValueError("Incomplete paired inputs")
    rows = []
    for rank, c in enumerate(reg, 1):
        f = a.dataset.joinpath(*c["gid"].split("__"))
        if (
            digest(f / (f.name + "_specification.json")) != c["spec"]
            or digest(f / (f.name + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Registered source changed")
        with TemporaryDirectory(dir=a.output.parent) as td:
            actual, repair, grade = released_task(
                c["gid"], f, c["truth"], Path(td), program_bounds=True
            )
            for mode, score in (
                ("authored", supplied[rank]),
                ("paired_exact", diag[rank]),
            ):
                q = float(score["choice"])
                if mode == "authored" and abs(q - c["truth"]) > 1e-10:
                    raise ValueError("Wrong authored coefficient")
                src = read(repair(q))
                lengths = measure(src, actual, 1)
                edge = contour_bounds(load_garmentcode(src), actual)
                rep, ed = grade(q)
                if rep != int(lengths["cap_and_joins"] and edge["within"]) or (
                    rep,
                    ed,
                ) != (int(score["repair"]), int(score["edit"])):
                    raise ValueError("Frozen CAD checks changed")
                rows.append(
                    {
                        "rank": rank,
                        "mode": mode,
                        "fullness_error": q - c["truth"],
                        "contour_lower_mm": edge["low"],
                        "contour_upper_mm": edge["high"],
                        "contour_pass": edge["within"],
                        "contour_undecided": edge["undecided"],
                        "cap_error_mm": lengths["max_cap_error_mm"],
                        "lost_joins": lengths["lost_joins"],
                        "repair": rep,
                        "edit": ed,
                        "joint": rep * ed,
                    }
                )
    save(a.output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "scores", "output"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
