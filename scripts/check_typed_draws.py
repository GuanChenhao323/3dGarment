"""Reproduce the treatment sizes from sealed blind drawings without grading data."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from draw_typed_construction import ARMS, CONE, TYPED
from grade_typed_construction import validate
from plan_conditional_links import private
from predict_stitch_program import digest

OUTPUT = "596de98cf8bb8c85801eefacaffb2acc2915738a46c0a62e1089c95f3c0c90e8"


def run(root, published):
    private(root)
    src = (
        ("typed_construction", "draw_typed_construction", OUTPUT),
        ("cone_draw", "draw_cone", CONE),
        ("typed_transfer", "transfer_typed_links", TYPED),
    )
    files = {}
    for k, s, h in src:
        if digest(root / k / "all/done.json") != h:
            raise ValueError("Different draws")
        files[k] = inputs(root / k, "all", s)[1]
    counts = {k: Counter() for k in ARMS}
    total = 0
    for i in range(1, 501):
        p, c, t = [checked(root / k, f, i) for k, f in files.items()]
        if any(
            p["input"][k] != files[k][f"case_{i:03d}.json"]
            for k in ("cone_draw", "typed_transfer")
        ):
            raise ValueError("Different rank")
        v = validate(p, c, t)
        a = v["early"]
        total += p["computed"]
        for k, z in v.items():
            counts[k].update(
                n=1,
                seams=len(z["rules"]),
                different_rules=int(z["rules"] != a["rules"]),
                different_goals=int(z["goal"] != a["goal"]),
                different_draws=int(z["drawing"] != a["drawing"]),
                different_solutions=int(z["solution"] != a["solution"]),
                rejections=int(z["drawing"]["status"] != "ok"),
                unsolved=int(z["solution"]["status"] != "ok"),
            )
    data = render([{"method": k, **v} for k, v in counts.items()])
    if published and data != Path("reports/construction_blind.csv").read_bytes():
        raise ValueError("Changed aggregate")
    print("additional solves", total)
    print(data.decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
