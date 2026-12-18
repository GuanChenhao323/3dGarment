"""Distinguish insufficient initial pairings from changes due to the capped redraw."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_paired_strict import PICKS
from grade_redraw import CROSS
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from seam_fragments import signature
from summarize_paired_strict import SCORES, G, P

TRAIN = "48cb375961b2c0e40f0818f3e0f25f0adbc754b6a2c0c35d6847ef46c0e0694f"

GROUPS = {
    "all": 500,
    "both": 113,
    "geometry_only": 28,
    "program_only": 13,
    "neither": 346,
    "unseen": 111,
    "novel": 42,
}
POLICIES = {G: ("procedure", "procedure_floor"), P: ("emitted", "ease_floor")}


def stratum(a, b):
    if a and b:
        return "both"
    if a or b:
        return "geometry_only" if a else "program_only"
    return "neither"


def summarize(x, t):
    return {
        **{
            f: x[f]
            for f in (
                "rejected",
                "swaps",
                "fixed_t2",
                "complete",
                "t2",
                "clean",
                "joint",
                "past_ten",
                "iou_ppm",
                "f1_ppm",
            )
        },
        "strict": t["complete"] * x["fixed_t2"],
        "exact": t["exact"],
        "incidence": t["incidence"],
        "exact_clean": t["exact"] * x["clean"],
        "exact_joint": t["exact"] * x["joint"],
    }


def trace(g, c, d):
    tags = ["all", stratum(c["scores"][G]["complete"], c["scores"][P]["complete"])]
    tags.extend(k for k in ("unseen", "novel") if c[k])
    arms = {}
    caps = {}
    for a, names in POLICIES.items():
        t = c["scores"][a]
        rows = g["arms"][a]["rows"]
        if t["complete"] != rows["raw"]["complete"]:
            raise ValueError("Initial match changed")
        z = {"raw": summarize(rows["raw"], t)}
        for name in names:
            for cap in (40, 10):
                k = f"{name}_{cap}"
                z[k] = summarize(rows[k], t)
            hi = rows[name + "_40"]
            lo = rows[name + "_10"]
            pick = d["arms"][a]["choices"][name + "_10"] if d["arms"][a] else {}
            if hi["clean"] and not lo["clean"]:
                if pick.get("failed"):
                    cause = "construction"
                elif not pick.get("after"):
                    cause = "requests"
                elif pick.get("cut"):
                    cause = "cut"
                elif lo["swaps"]:
                    cause = "accepted"
                else:
                    raise ValueError("Unaccounted loss")
            else:
                cause = "none"
            caps[a + "_" + name] = {
                "lost_switch": int(hi["swaps"] > lo["swaps"]),
                "new_switch": int(lo["swaps"] > hi["swaps"]),
                "lost_clean": int(hi["clean"] > lo["clean"]),
                "new_clean": int(lo["clean"] > hi["clean"]),
                **{
                    k: int(cause == k)
                    for k in ("construction", "requests", "cut", "accepted")
                },
            }
        arms[a] = z
    return {"groups": tags, "arms": arms, "caps": caps}


def total(values):
    return {k: sum(z[k] for z in values) for k in sorted(values[0])}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing ranks")
    out = []
    for key, n in GROUPS.items():
        group = [r for r in rows if key in r["groups"]]
        if len(group) != n:
            raise ValueError("Stratum changed")
        for a in POLICIES:
            for k in sorted(group[0]["arms"][a]):
                out.append(
                    {
                        "stratum": key,
                        "arm": a,
                        "policy": k,
                        "n": n,
                        **total([r["arms"][a][k] for r in group]),
                    }
                )
    caps = [
        {"policy": k, **total([r["caps"][k] for r in rows])}
        for k in sorted(rows[0]["caps"])
    ]
    return {"paired_drawing_strata.csv": out, "paired_drawing_limits.csv": caps}


def run(root, cross, first, published):
    b = root / "edge_balance/paired_strict"
    a, gi = inputs(b / "grade", "all", "grade_paired_strict")
    _, di = inputs(b, "all", "draw_paired_strict")
    other, ci = inputs(cross, "all", "cross_generator_coverage")
    if (
        digest(b / "grade/all/done.json") != SCORES
        or digest(b / "all/done.json") != PICKS
        or digest(cross / "all/done.json") != CROSS
        or other["validation"] != DEVELOPMENT
    ):
        raise ValueError("Changed sources")
    for training in (
        root.parent / "paired",
        Path.home() / "sim_outputs/stitch_program_0f9e492/paired",
    ):
        if digest(training / "geometry.train.jsonl") != TRAIN:
            raise ValueError("Changed training geometry")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "scores": SCORES,
        "cross": CROSS,
        "train": TRAIN,
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "grade_paired_strict",
                    "cross_generator_coverage",
                    "summarize_paired_strict",
                    "grade_redraw",
                )
            ),
        },
    }
    out = b / "strata"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed strata")
        print("Verified topology and budget decomposition")
        return

    def evaluate(i, name):
        g = checked(b / "grade", gi, i)
        d = checked(b, di, i)
        c = checked(cross, ci, i)
        if (
            g["input"][0] != di[name]
            or g["input"][-1] != c["input"]["grade8"]
            or d["input"][0] != c["input"]["draw8"]
        ):
            raise ValueError("Different designs")
        return {"input": [gi[name], ci[name], di[name]], **trace(g, c, d)}

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cross", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
