"""Reconstruct both whole-design comparisons from sealed per-image grades."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_paired_drawings as extra

grade = extra.grade
study = extra.new
draw = study.draw
ORIGINAL = "d6282d0ea8e8103c48c75ae88bfc089e46fefc2d615a39eb526f69ef1e9eb950"
ADDED = "be4b9eaf6ee53cad741de4cdf98c67a9bdbef1bdba5a005bd8c12ccd3510d6f7"


def verify(folder, receipt):
    files = draw.study.prior.check(folder, receipt)
    for part in ("first", "all"):
        base.check(folder, part)
    small = read(folder / "first/done.json")["files"]
    if set(small) != {f"case_{i:03d}.json" for i in PILOT} or any(
        v != files[k] for k, v in small.items()
    ):
        raise ValueError("Pilot mismatch")
    return folder, files


def check(scores, exact):
    raw = scores["raw"]
    for m in grade.CONTROLS:
        r = scores[m]
        if (
            sum(
                r[k]
                for k in (
                    "generation_rejected",
                    "solver_failed",
                    "relation_rejected",
                    "valid",
                )
            )
            != 1
            or not 0 <= r["peak_um"] <= (0 if m == "raw" else 10000)
            or not 0 <= r["verified"] <= r["strict"] <= r["complete"] <= r["valid"]
            or r["strict"] != r["t2"] * r["complete"]
            or r["exact_verified"] != r["verified"] * exact
            or r["joint"] != r["verified"] * r["full_rule"] * r["self_pass"]
            or r["exact_joint"] != r["joint"] * exact
            or (
                r["valid"]
                and (
                    r["over"] != raw["over"] - r["fixed"] + r["harmed"]
                    or r["matched"] != raw["matched"]
                )
            )
        ):
            raise ValueError("Invalid geometry accounting")


def combine(root, paired, refs):
    orig = root / draw.study.STUDY
    cur = root / study.STUDY
    inputs = study.sources(root, paired)
    old = verify(orig / "geometry", ORIGINAL)
    add = verify(cur / "geometry", ADDED)
    discrete = verify(orig / "grade", grade.DISCRETE)
    labels = verify(cur / "grade", extra.LABELS)
    prev = verify(orig / "draw", grade.DRAW)
    new = verify(cur / "draw", extra.DRAW)
    if (
        read(old[0] / "protocol.json")["code"] != digest(Path(grade.__file__))
        or read(add[0] / "protocol.json")["code"] != digest(Path(extra.__file__))
        or read(new[0] / "protocol.json") != study.stamp(paired)
        or any(
            read(p / "protocol.json")["refs"] != digest(refs)
            for p, _ in (old, add, discrete, labels)
        )
    ):
        raise ValueError("Changed evaluation")
    former = []
    merged = []
    total = 0
    for i in range(1, 501):
        a, b, d, g, y, z = [
            checked(*x, i) for x in (old, add, discrete, labels, prev, new)
        ]
        pred = checked(*inputs[1], i)
        key = f"case_{i:03d}.json"
        owners, _, _ = study.load(inputs, i)
        if (
            a["owners"] != y["owners"]
            or z["owners"] != owners
            or b["owners"] != owners
            or a["input"] != prev[1][key]
            or b["input"] != new[1][key]
            or b["grade"] != labels[1][key]
            or d["input"] != y["input"]
            or g["input"] != z["input"]
            or z["input"] != inputs[1][1][key]
            or any(
                a[k] != g[k] or a[k] != d[k]
                for k in ("group", "unseen", "novel", "new")
            )
            or set(b["scores"]) != set(z["outputs"])
            or set(a["scores"]) != set(draw.INPUTS)
            or a["scores"]["roles"] != a["scores"][owners["roles"]]
        ):
            raise ValueError("Unpaired drawings")
        total += len(b["scores"])
        former.append(a)
        scores = {**a["scores"], **b["scores"]}
        for m in draw.INPUTS:
            check(scores[m], d["scores"][m]["exact"])
        values = {m: scores[owners[m]] for m in study.ARMS}
        for m, v in values.items():
            check(v, g["scores"][m]["exact"])
        diff = g["scores"]["joint"]["exact"] - g["scores"]["separate"]["exact"]
        outside = int(any(k["outside"] for k in pred["detail"]))
        if outside > g["different"] or g["different"] != int(
            owners["joint"] != owners["separate"]
        ):
            raise ValueError("Wrong classification")
        merged.append(
            {
                "scores": values,
                "delta": diff,
                "outside": outside,
                **{k: g[k] for k in ("different", "unseen", "new", "novel", "group")},
            }
        )
    if total != 97:
        raise ValueError("Wrong new drawing count")
    for k, rows in grade.tables(former).items():
        buf = render(rows)
        if (
            buf != (old[0] / "all" / k).read_bytes()
            or buf != Path("reports", k).read_bytes()
        ):
            raise ValueError("Original report drift")
    return merged


def gate(summary):
    a, b = (summary["all", m, "program"] for m in ("joint", "separate"))
    return {
        "verification_gain": int(a["verified"] > b["verified"]),
        "joint_retained": int(a["joint"] >= b["joint"]),
        "fidelity": int(all(a[k] >= b[k] - 5000 for k in ("iou_ppm", "f1_ppm"))),
    }


def tables(data):
    totals = {}
    pairs = []
    effects = []
    for tag, n in {**SUPPORT, "new": 89, "different": 36}.items():
        rows = [r for r in data if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        vals = {}
        for m in study.ARMS:
            for proj in grade.CONTROLS:
                v = [r["scores"][m][proj] for r in rows]
                z = {k: sum(x[k] for x in v) for k in grade.FIELDS}
                z["peak_um"] = max(x["peak_um"] for x in v)
                for k in ("iou_ppm", "f1_ppm"):
                    z[k] = round(z[k] / n)
                totals[tag, m, proj] = {
                    "support": tag,
                    "layout": m,
                    "method": proj,
                    "n": n,
                    **z,
                }
                vals[m, proj] = np.array([[x[k] for k in grade.METRICS] for x in v])
        for layout, method in (
            ("separate", "program"),
            ("partners", "program"),
            ("joint", "raw"),
            ("joint", "equal"),
            ("joint", "mode"),
        ):
            delta = vals["joint", "program"] - vals[layout, method]
            scales = np.array(
                [1000000 if k.endswith("_ppm") else 1 for k in grade.METRICS]
            )
            intervals = cluster([r["group"] for r in rows], delta / scales)
            for k, col, ci in zip(grade.METRICS, delta.T, intervals, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "layout": "joint",
                        "method": "program",
                        "other_layout": layout,
                        "baseline": method,
                        "metric": k,
                        "rise": int((col > 0).sum()),
                        "fall": int((col < 0).sum()),
                        **{
                            q: ci[q]
                            for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    for flag in (0, 1):
        for change in (-1, 0, 1):
            sub = [
                r["scores"]
                for r in data
                if r["different"] and r["outside"] == flag and r["delta"] == change
            ]
            for metric in ("complete", "t2", "verified", "joint", "exact_joint"):
                a, b = (
                    [v[m]["program"][metric] for v in sub]
                    for m in ("joint", "separate")
                )
                effects.append(
                    {
                        "outside": flag,
                        "contour_delta": change,
                        "metric": metric,
                        "n": len(sub),
                        "after": sum(a),
                        "before": sum(b),
                        "gain": sum(x > y for x, y in zip(a, b, strict=True)),
                        "loss": sum(x < y for x, y in zip(a, b, strict=True)),
                    }
                )
    return {
        "paired_drawings.csv": list(totals.values()),
        "paired_drawing_pairs.csv": pairs,
        "paired_effects.csv": effects,
        "paired_position_drawing_gate.csv": [gate(totals)],
    }


def run(root, paired, refs, published):
    private(root)
    out = root / study.STUDY / "comparison_v2"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "source": ORIGINAL,
        "extra": ADDED,
        "refs": digest(refs),
    }
    if published:
        base.check(out, "all")
        if read(out / "protocol.json") != meta:
            raise ValueError("Wrong inputs")
    reports = tables(combine(root, paired, refs))
    if not published:
        record_json(out / "protocol.json", meta)
        finish(out, "all", {}, reports)
    for k, rows in reports.items():
        buf = render(rows)
        if buf != (out / "all" / k).read_bytes() or (
            published and buf != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed result")
    print("archived comparison", digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
