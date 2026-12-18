"""Reconcile original rows and quantify schedule and reader effects at equal budgets."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from reserve_motion import BRANCHES, POLICIES, REASONS
from seam_fragments import signature
from summarize_visual_mates import interval

SCHEDULES = ("original", *BRANCHES)
METRICS = (
    "joint",
    "verified",
    "t2",
    "self_pass",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "over",
    "harmed",
)
BASE = Path("reports/role_draw_scores.csv")


def summarize(g, m, s):
    seq = [r["scores"][m][s] for r in g]
    totals = {k: sum(t[k] for t in seq) for k in seq[0]}
    n = len(seq)
    totals["peak_um"] = max(v["peak_um"] for v in seq)
    totals["mean_peak_um"] = round(sum(t["peak_um"] for t in seq) / totals["valid"])
    totals["cd_um"] = round(totals["cd_um"] / totals["valid"])
    for k in ("iou", "f1"):
        totals[k + "_sum"] = totals[k + "_ppm"]
        totals[k + "_ppm"] = round(totals[k + "_sum"] / n)
    if (
        not 0
        <= totals["joint"]
        <= totals["verified"]
        <= totals["complete"]
        <= totals["valid"]
        <= n
    ):
        raise ValueError("Wrong stage counts")
    if totals["valid"] + totals["relation_rejected"] != n:
        raise ValueError("Lost output")
    return totals


def gate(rows, m, s):
    counts = Counter(r["status"][m][s] for r in rows)
    for r in rows:
        x = r["scores"][m]
        status = r["status"][m][s]
        if status == "accepted":
            if (
                x["original"]["self_pass"]
                or not x[s]["self_pass"]
                or x[s]["peak_um"] > 30000
            ):
                raise ValueError("Unsafe acceptance")
        elif x[s] != x["original"]:
            raise ValueError("Changed fallback")
    if set(counts) - set(REASONS) - {"rejected"}:
        raise ValueError("Unclassified trial")
    return {k: counts[k] for k in ("rejected", *REASONS)}


def contrasts():
    for m in POLICIES:
        for a, b in (
            ("staged", "direct"),
            ("staged", "original"),
            ("direct", "original"),
        ):
            yield m, a, m, b
    for m in POLICIES:
        if m != "program":
            for s in SCHEDULES:
                yield "program", s, m, s


def decision(scores, pairs):
    a, b = [
        next(
            r
            for r in scores
            if r["method"] == "program" and r["schedule"] == s and r["support"] == "all"
        )
        for s in ("staged", "direct")
    ]
    primary = next(
        r
        for r in pairs
        if (r["method"], r["schedule"], r["control"], r["baseline"], r["metric"])
        == ("program", "staged", "program", "direct", "joint")
    )
    signal = primary["group_lo"] > 0
    verify = a["verified"] >= b["verified"]
    fidelity = all(
        a[k + "_sum"] >= b[k + "_sum"] - 5000 * a["n"] for k in ("iou", "f1")
    )
    return {
        "signal": int(signal),
        "verify": int(verify),
        "fidelity": int(fidelity),
        "advance": int(signal and verify and fidelity),
    }


def tables(rows):
    scores = []
    pairs = []
    reasons = []
    with BASE.open(encoding="utf8", newline="") as f:
        old = {(r["support"], r["method"]): r for r in csv.DictReader(f)}
    for label, n in (("all", 500), ("novel", 42)):
        g = [r for r in rows if label == "all" or r["novel"]]
        if len(g) != n:
            raise ValueError("Changed support")
        for m in POLICIES:
            for s in SCHEDULES:
                z = summarize(g, m, s)
                ident = {"support": label, "method": m, "schedule": s, "n": n}
                if s == "original":
                    if any(
                        int(v) != z[k]
                        for k, v in old[label, m].items()
                        if k not in ident
                    ):
                        raise ValueError("Different starting point")
                else:
                    reasons.append({**ident, **gate(g, m, s)})
                scores.append({**ident, **z})
    for m, a, c, b in contrasts():
        delta = np.array(
            [
                [r["scores"][m][a][k] - r["scores"][c][b][k] for k in METRICS]
                for r in rows
            ],
            float,
        )
        delta *= np.array([1e-6 if k.endswith("_ppm") else 1.0 for k in METRICS])
        stats = cluster([r["group"] for r in rows], delta)
        for k, col, (avg, lo, hi), t in zip(
            METRICS, delta.T, interval(delta), stats, strict=True
        ):
            if abs(avg - t["delta_ppm"]) > 1:
                raise ValueError("Bootstrap point differs")
            pairs.append(
                {
                    "method": m,
                    "schedule": a,
                    "control": c,
                    "baseline": b,
                    "metric": k,
                    "n": len(rows),
                    "higher": int(sum(col > 0)),
                    "lower": int(sum(col < 0)),
                    "delta_ppm": int(avg),
                    "lo_ppm": int(lo),
                    "hi_ppm": int(hi),
                    "groups": t["groups"],
                    "group_lo": t["lo_ppm"],
                    "group_hi": t["hi_ppm"],
                }
            )
    return {
        "motion_scores.csv": scores,
        "motion_gate.csv": reasons,
        "motion_pairs.csv": pairs,
        "motion_decision.csv": [decision(scores, pairs)],
    }


def run(root, published):
    private(root)
    p = root / "motion_grade"
    out = root / "motion_report"
    m, idx = inputs(p, "all", "grade_reserved_motion")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "grade_reserved_motion",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                )
            ),
        },
        "parent": digest(p / "all/done.json"),
        "base": digest(BASE),
    }
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed report protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    data = tables(
        [
            {k: v for k, v in checked(p, idx, i).items() if k != "proof"}
            for i in range(1, 501)
        ]
    )
    if not published:
        finish(out, "all", {}, data)
    for k, v in data.items():
        if (
            published
            and not render(v)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Changed published values")
        print(k, digest(out / "all" / k))
    for r in data["motion_scores.csv"]:
        if r["support"] == "all":
            print(
                *(
                    r[k]
                    for k in (
                        "method",
                        "schedule",
                        "t2",
                        "verified",
                        "joint",
                        "self_pass",
                        "iou_ppm",
                        "f1_ppm",
                    )
                )
            )
    print(data["motion_decision.csv"])
    print(digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
