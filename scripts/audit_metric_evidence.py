"""Post-hoc exact paired checks and sensitivity of verified counts to vertex motion."""

import argparse
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from metric_policy_factorial import MODES
from predict_stitch_program import digest, read, record_json
from score_metric_factorial import PAIRS
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import write


def exact(a, b):
    n = a + b
    return min(
        Fraction(1), Fraction(2 * sum(comb(n, i) for i in range(min(a, b) + 1)), 2**n)
    )


def holm(p):
    out = [None] * len(p)
    last = Fraction(0)
    for j, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        last = max(last, min(Fraction(1), p[i] * (len(p) - j)))
        out[i] = last
    return out


def inspect(r, d):
    row = {"rank": r["rank"], "unseen": r["unseen"]}
    for m in MODES:
        s = r[m]
        v = d[m]
        if any(v[k] != s[k] for k in ("valid", "over_10", "cut_ok")):
            raise ValueError("Changed geometry")
        ok = s["verified"]
        row[m] = {
            "verified": ok,
            "exact_verified": s["exact_verified"],
            "within": int(ok and not v["over_10"]),
            "orientation_change": ok * v["orientation"],
            "motion_um": v["motion_um"],
        }
    return row


def summarize(rows):
    checks = []
    moves = []
    for tag, g in groups(rows):
        for m in MODES:
            v = [r[m] for r in g if r[m]["verified"]]
            y = [x["motion_um"] for x in v]
            moves.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    "verified": len(v),
                    "exact_verified": sum(x["exact_verified"] for x in v),
                    "within": sum(x["within"] for x in v),
                    "orientation_change": sum(x["orientation_change"] for x in v),
                    "median_um": round(np.median(y)) if y else "",
                    "max_um": max(y, default=""),
                }
            )
        for metric in ("verified", "exact_verified", "within"):
            pairs = []
            p = []
            for a, b in PAIRS:
                x = [r[a][metric] - r[b][metric] for r in g]
                up, down = x.count(1), x.count(-1)
                pairs.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": a,
                        "control": b,
                        "metric": metric,
                        "higher": up,
                        "lower": down,
                        "tied": x.count(0),
                    }
                )
                p.append(exact(up, down))
            for pair, v, h in zip(pairs, p, holm(p), strict=True):
                checks.append(
                    dict(**pair, p_ppm=round(1000000 * v), holm_ppm=round(1000000 * h))
                )
    return moves, checks


def run(drawings, graded, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg = read(graded / "protocol.json")
    draws = read(drawings / "all/done.json")
    scores = read(graded / "all/done.json")
    if (
        cfg["source"] != digest(drawings / "protocol.json")
        or draws["source"] != cfg["source"]
        or cfg["code"] != digest(Path(__file__).with_name("score_metric_factorial.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or scores["source"] != digest(graded / "protocol.json")
        or len(scores["files"]) != 500
        or len(draws["files"]) != 500
    ):
        raise ValueError("Inconsistent trial")
    rows = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        x = read(graded / name)
        d = read(drawings / name)
        if (
            x["rank"] != i
            or d["rank"] != i
            or digest(graded / name) != scores["files"][name]
            or not digest(drawings / name) == draws["files"][name] == x["source"][0]
        ):
            raise ValueError("Changed file")
        rows.append(inspect(x, d))
    moves, checks = summarize(rows)
    a = [r["program"]["verified"] - r["measured"]["verified"] for r in rows]
    b = [r["program_raw"]["verified"] - r["geometry_raw"]["verified"] for r in rows]
    joint = {
        "n": len(rows),
        "different": sum(i != j for i, j in zip(a, b, strict=True)),
        "same_win": sum(i == j == 1 for i, j in zip(a, b, strict=True)),
        "same_loss": sum(i == j == -1 for i, j in zip(a, b, strict=True)),
    }
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "data": digest(graded / "all/done.json"),
            "rows": rows,
        },
    )
    write(out / "movement.csv", moves)
    write(out / "checks.csv", checks)
    write(out / "overlap.csv", [joint])
    print(len(rows), len(moves), len(checks), joint)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("drawings", "graded", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
