"""Reconstruct distinct failures per edit and give each garment equal weight."""

import argparse
import sys
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_locked_edges import LOCK, tables
from locked_edge_response import ARMS, READERS
from predict_stitch_program import digest

STAGES = ("blocked", "target_miss", "neighbor", "cut", "success")


def stage(z):
    if z["blocked"]:
        if any(z[k] for k in ("success", "target", "harm", "cut", "broken")):
            raise ValueError("Scored an unrealized edit")
        return "blocked"
    if (z["broken"] > 0) != bool(z["harm"]) or bool(z["success"]) != bool(
        z["target"] and not z["harm"] and not z["cut"]
    ):
        raise ValueError("Different success definition")
    if not z["target"]:
        return "target_miss"
    if z["harm"]:
        return "neighbor"
    return "cut" if z["cut"] else "success"


def summary(rows):
    result = []
    for arm in ARMS:
        designs = [r[arm] for r in rows]
        for group in (
            "valid",
            "plus",
            "minus",
            "model_only",
            "lookup_only",
            "neither",
            "matched",
        ):
            trials = []
            for d in designs:
                if (
                    len(d["trial"]) != d["matched"]
                    or sum(t["valid"] for t in d["trial"]) != d["valid"]
                ):
                    raise ValueError("Wrong matched count")
                seq = []
                for t in d["trial"]:
                    who = next(
                        (k + "_only" for k, v in t["hit"].items() if v), "neither"
                    )
                    if len(t["edits"]) != 4:
                        raise ValueError("Unbalanced trials")
                    for j, e in enumerate(t["edits"]):
                        if group == "matched" or (
                            t["valid"]
                            and group in ("valid", who, "plus" if j % 2 else "minus")
                        ):
                            seq.append(e)
                if seq:
                    trials.append(seq)
            if not trials:
                continue
            for k in READERS:
                f = Counter(stage(e[k]) for d in trials for e in d)
                values = [sum(e[k]["success"] for e in d) / len(d) for d in trials]
                result.append(
                    {
                        "arm": arm,
                        "group": group,
                        "reader": k,
                        "inputs": len(designs),
                        "designs": len(trials),
                        "attempts": sum(f.values()),
                        **{s: f[s] for s in STAGES},
                        "rate_ppm": round(sum(values) * 1e6 / len(values)),
                        "yield_ppm": round(sum(values) * 1e6 / len(designs)),
                    }
                )
    return result


def run(root):
    p = root / "locked_grades"
    meta, idx = inputs(p, "all", "grade_locked_edges")
    _, draw = inputs(root / "locked_responses", "all", "locked_edge_response")
    if (
        meta["sources"][0] != LOCK
        or digest(root / "locked_responses/all/done.json") != LOCK
        or digest(p / "all/done.json")
        != "54a7cedbe2c4387f55a34527a71234cce7fe2af12decb3e5abd38e65b02e046c"
    ):
        raise ValueError("Different records")
    rows = [checked(p, idx, i) for i in range(1, 501)]
    if any(r["input"][0] != draw[f"case_{i:03d}.json"] for i, r in enumerate(rows, 1)):
        raise ValueError("Wrong intervention")
    for k, t in tables(rows).items():
        if render(t) != (p / "all" / k).read_bytes():
            raise ValueError("Changed totals")
    sys.stdout.buffer.write(render(summary(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
