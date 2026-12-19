"""Reproduce the aggregate description of the unique unfamiliar ordered witness."""

import sys
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest


def verify(root):
    audit = root / "cover_instructions"
    draws = root / "within_roster"
    if (
        digest(audit / "all/done.json")
        != "52bb1fd23c424daf7a2a4ae7bd47c19c38bbbabe6b9b96324ec2320b701ae06a"
    ):
        raise ValueError("Wrong archive")
    a, ix = inputs(audit, "all", "audit_cover_instructions")
    _, jx = inputs(draws, "all", "select_within_roster")
    if a["sources"][1] != digest(draws / "all/done.json"):
        raise ValueError("Different prediction bank")
    hits = 0
    for i in range(1, 501):
        r = checked(audit, ix, i)
        if not r["novel"] or not r["values"]["all"]["operations_sewn"]:
            continue
        s = checked(draws, jx, i)
        indices = [int(j) for j, v in r["scored"].items() if v["operations_sewn"]]
        if (
            len(indices) != 1
            or indices[0] != r["choices"]["pooled"]
            or indices[0] != r["choices"]["within"]
        ):
            raise ValueError("Different witnesses")
        v = s["plans"]["within"]
        flags = r["scored"][str(indices[0])]
        if not (
            s["plans"]["pooled"] == v
            and flags["operations_fixed_sewn"]
            and not flags["operations_exact"]
            and not flags["mode_sewn"]
            and r["input"][1] == jx[f"case_{i:03d}.json"]
        ):
            raise ValueError("Unexpected match")
        deltas = Counter(
            (x[0] if x else "equal", y[0] if y else "equal")
            for x, y in zip(v["mode"], v["operations"], strict=True)
            if x != y
        )
        kinds = Counter(y[0] if y else "equal" for y in v["operations"])
        if not (
            len(v["slots"]) == 14
            and len(v["stitches"]) == 53
            and kinds == {"equal": 51, "gather": 2}
            and deltas == {("ease", "equal"): 2}
        ):
            raise ValueError("Different declaration changes")
        hits += 1
    if hits != 1:
        raise ValueError("Unexpected number of witnesses")
    print(
        "One shared choice with 14 panels, 53 stitches and two ease-to-equality changes"
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
