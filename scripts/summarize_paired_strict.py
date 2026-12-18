"""Paired joint, fidelity and fixed-map changes across the two autonomous outputs."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_paired_strict import ARMS, LIMITS, PLAN, POLICIES
from draw_port_stream import checked
from grade_paired_strict import FIELDS, PICKS
from predict_stitch_program import digest, record_json
from seam_fragments import signature

SCORES = "927959d2ef42f2777863048f6225fb199763c01bab84b5188d8f78c669e1ef34"
BINARY = ("fixed_t2", "t2", "clean", "joint", "cut", "complete")
G = "geometry"
P = "program"


def labels(arm):
    return ["raw", *[f"{m}_{d}" for d in LIMITS for m in POLICIES[arm]]]


def contrasts():
    pairs = [(P, "raw", G, "raw")]
    for cap in LIMITS:

        def add(a, m, b, n, cap=cap):
            pairs.append((a, f"{m}_{cap}", b, n if n == "raw" else f"{n}_{cap}"))

        for m in (
            "procedure",
            "length",
            "equal",
            "procedure_floor",
            "length_floor",
            "raw",
        ):
            add(P, "emitted", G, m)
        add(P, "ease_floor", G, "procedure_floor")
        add(P, "procedure", G, "procedure")
        for m in ("raw", "procedure", "ease_floor"):
            add(P, "emitted", P, m)
        add(G, "procedure", G, "raw")
        add(G, "procedure", G, "equal")
    for a, m in ((P, "emitted"), (G, "procedure")):
        pairs.append((a, m + "_40", a, m + "_10"))
    return pairs


def validate(z):
    if set(z) != set(FIELDS) or any(v < 0 for v in z.values()):
        raise ValueError("Malformed metrics")
    if z["rejected"]:
        if any(v for k, v in z.items() if k not in ("rejected", "targets")):
            raise ValueError("Credit for a rejection")
        return
    if (
        z["initial"] + z["gained"] - z["lost"] != z["matched"]
        or z["matched"] > min(z["predicted"], z["targets"])
        or z["hit"] > z["matched"]
    ):
        raise ValueError("Match accounting")
    if z["complete"] != int(0 < z["matched"] == z["predicted"] == z["targets"]) or z[
        "no_match"
    ] != int(not z["matched"]):
        raise ValueError("Wrong completeness")
    if (
        z["clean"]
        != int(z["complete"] and z["t2"] and not z["cut"] and z["matched"] == z["hit"])
        or z["joint"] != z["clean"] * z["own"] * z["instructions"]
    ):
        raise ValueError("Wrong gate")
    if z["swaps"] and (not z["own"] or z["failed"] or z["cut"]):
        raise ValueError("Invalid switch")


def gate(a, b, pairs, cap):
    t = next(v for v in pairs if v["metric"] == "fixed_t2")
    y = next(v for v in pairs if v["metric"] == "clean")
    cost = int(
        a["cut"] <= b["cut"]
        and all(a[f] >= b[f] - 2500000 for f in ("iou_ppm", "f1_ppm"))
    )
    wins = int(t["delta_ppm"] > 0 and y["delta_ppm"] > 0)
    return {
        "cap": cap,
        "cost": cost,
        "wins_both": wins,
        "advantage": cost * wins,
        "both_intervals_positive": int(y["lo_ppm"] > 0 and t["lo_ppm"] > 0),
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong ranks")
    groups = [r["topology"] for r in rows]
    seq = {}
    sums = {}
    transfer = []
    for a in ARMS:
        for m in labels(a):
            x = [r["arms"][a]["rows"][m] for r in rows]
            seq[a, m] = x
            for v in x:
                validate(v)
                if m.endswith("_10") and (v["past_ten"] or v["motion_um"] > 10000):
                    raise ValueError("Excess movement")
            raw = seq[a, "raw"]
            if any(
                v["rejected"] != w["rejected"]
                or v["cut"] > w["cut"]
                or v["initial"] != w["matched"]
                or v["targets"] != w["targets"]
                for v, w in zip(x, raw, strict=True)
            ):
                raise ValueError("Different inputs")
            d = {k: sum(v[k] for v in x) for k in FIELDS}
            sums[a, m] = {"arm": a, "policy": m, "n": 500, **d}
            if m == "raw":
                if (d["fixed_t2"], d["clean"]) != ((80, 59) if a == G else (83, 58)):
                    raise ValueError("Different raw")
                continue
            for group in ("complete", "incomplete", "rejected"):
                data = [
                    (v, w)
                    for v, w in zip(x, raw, strict=True)
                    if (
                        "rejected"
                        if w["rejected"]
                        else "complete"
                        if w["complete"]
                        else "incomplete"
                    )
                    == group
                ]
                z = {
                    "arm": a,
                    "policy": m,
                    "start": group,
                    "n": len(data),
                    "swaps": sum(v["swaps"] for v, w in data),
                }
                for f in ("fixed_t2", "clean", "complete"):
                    z[f + "_before"] = sum(w[f] for v, w in data)
                    z[f + "_gain"] = sum(v[f] > w[f] for v, w in data)
                    z[f + "_loss"] = sum(v[f] < w[f] for v, w in data)
                transfer.append(z)
    pairs = []
    decisions = []
    for a, m, b, n in contrasts():
        diffs = [
            [x[f] - y[f] for f in BINARY]
            for x, y in zip(seq[a, m], seq[b, n], strict=True)
        ]
        ci = cluster(groups, diffs)
        records = []
        for j, f in enumerate(BINARY):
            col = [r[j] for r in diffs]
            records.append(
                {
                    "arm": a,
                    "policy": m,
                    "control_arm": b,
                    "control": n,
                    "metric": f,
                    "gain": col.count(1),
                    "loss": col.count(-1),
                    **ci[j],
                }
            )
        if (
            a == P
            and b == G
            and m.startswith("emitted_")
            and n == m.replace("emitted", "procedure")
        ):
            decisions.append(
                gate(sums[a, m], sums[b, n], records, int(m.split("_")[-1]))
            )
        pairs.extend(records)
    if len(decisions) != 2 or [d["cap"] for d in decisions] != list(LIMITS):
        raise ValueError("Missing primary contrast")
    return {
        "paired_drawing_scores.csv": list(sums.values()),
        "paired_drawing_effects.csv": pairs,
        "paired_drawing_transfer.csv": transfer,
        "paired_drawing_gate.csv": decisions,
    }


def run(root, published):
    src = root / "edge_balance/paired_strict/grade"
    a, idx = inputs(src, "all", "grade_paired_strict")
    if (
        digest(src / "all/done.json") != SCORES
        or a["locks"][0] != PICKS
        or a["plan"] != digest(PLAN)
    ):
        raise ValueError("Wrong study")
    out = src.parent / "summary"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "scores": SCORES,
        "helpers": {
            **a["helpers"],
            **signature(("grade_paired_strict", "cluster_plan_rules")),
        },
    }
    t = tables([checked(src, idx, i) for i in range(1, 501)])
    if published:
        prev, _ = inputs(out, "all", Path(__file__).stem)
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed comparison")
        print("Verified paired strict drawings")
        return
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private only")
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    finish(out, "all", {}, t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
