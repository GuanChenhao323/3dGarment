"""Distinguish repeated selection of an identical draft from a different generated input."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from grade_assignment_prior import DRAW as FIRST
from repeat_assignment_grade import (
    DRAW,
    SEEDS,
    checked,
    digest,
    private,
    read,
    save,
    signature,
)


def compare(a, b):
    x = a["drawing"]
    y = b["drawing"]
    return {
        "same_status": int(x["status"] == y["status"]),
        "same_addresses": int(
            x["status"] == y["status"] == "ok"
            and x["geometry"]["stitches"] == y["geometry"]["stitches"]
        ),
        "same_geometry": int(x == y and x["status"] == "ok"),
        "same_commands": int(a["rules"]["original"] == b["rules"]["original"]),
        "same_program": int(
            x == y
            and x["status"] == "ok"
            and a["rules"]["original"] == b["rules"]["original"]
        ),
    }


def run(root, published):
    private(root)
    a = root / "assignment_prior"
    b = root / "assignment_repeat"
    c = root / "assignment_repeat_grade"
    _, ia = inputs(a, "all", "draw_assignment_prior")
    ib = read(b / "all.json")["files"]
    ic = read(c / "all.json")["files"]
    m = read(c / "protocol.json")
    if not (
        digest(a / "all/done.json") == FIRST
        and digest(b / "all.json") == m["draw"] == DRAW
        and m["code"] == digest(Path("scripts/repeat_assignment_grade.py"))
        and m["helpers"] == signature(m["helpers"])
    ):
        raise ValueError("Draft receipts")
    rows = []
    for i in read(b / "protocol.json")["schedule"]:
        v = checked(a, ia, i)["programs"][0]
        candidates = {
            "1212": {"drawing": v["drawings"]["combined"], "rules": v["rules"]},
            **checked(b, ib, i)["runs"],
        }
        g = checked(c, ic, i)
        if g["input"] != ib[f"case_{i:03d}.json"]:
            raise ValueError("Different input")
        for p, q in (("1212", SEEDS[0]), ("1212", SEEDS[1]), SEEDS):
            rows.append(
                {
                    "model": p,
                    "other_model": q,
                    "other": g["other"],
                    "motivation": g["motivation"],
                    **compare(candidates[p], candidates[q]),
                }
            )
    out = []
    for p, q in (("1212", SEEDS[0]), ("1212", SEEDS[1]), SEEDS):
        for subset, n in (("other", 110), ("motivation", 1)):
            data = [
                r
                for r in rows
                if r["model"] == p and r["other_model"] == q and r[subset]
            ]
            if len(data) != n:
                raise ValueError("Coverage")
            out.append(
                {
                    "subset": subset,
                    "n": n,
                    "model": p,
                    "other_model": q,
                    **{
                        k: sum(v[k] for v in data)
                        for k in data[0]
                        if k.startswith("same_")
                    },
                }
            )
    save(root / "assignment_grade/all", {"assignrepeat_identity.csv": out}, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
