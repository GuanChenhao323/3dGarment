"""Check whether a membership permutation changes the actual groups on verified gains."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from pool_gather_laws import links
from predict_stitch_program import digest


def audit(draw, grade):
    _, df = inputs(draw, "all", "draw_ratio_groups")
    info, gf = inputs(grade, "all", "grade_ratio_groups")
    if info["pred"] != digest(draw / "protocol.json"):
        raise ValueError("Unpaired grade")
    count = Counter()
    for i in range(1, 501):
        a = checked(grade, gf, i)
        b = checked(draw, df, i)
        if a["input"] != df[f"case_{i:03d}.json"]:
            raise ValueError("Stale case")
        z = a["scores"]
        q = b["graph"]["groups"]
        group = "unchanged" if links(q["learned"]) == links(q["shuffle"]) else "changed"
        count[group, "total"] += 1
        count[group, "same_plan"] += b["plans"]["learned"] == b["plans"]["shuffle"]
        count[group, "same_verified"] += (
            z["learned"]["verified"] == z["shuffle"]["verified"]
        )
        count[group, "gains"] += z["learned"]["verified"] > z["common"]["verified"]
        count[group, "losses"] += z["learned"]["verified"] < z["common"]["verified"]
    for (tag, key), value in sorted(count.items()):
        print(tag, key, value)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "grade"):
        ap.add_argument(k, type=Path)
    audit(**vars(ap.parse_args()))
