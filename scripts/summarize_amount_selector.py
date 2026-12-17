"""Pair numerical decisions with their independently verified projection outcomes."""

import argparse
from pathlib import Path

import numpy as np
from audit_amount_selector import PROJECTION
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_amount_selector import METHODS
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

AUDIT = "a572a09b32ca7c308cb8ba845296262db637fff0fac652476f69476747f10081"
ENDPOINTS = (
    "joint",
    "verified",
    "full_rule",
    "self_pass",
    "t2",
    "strict",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "hits",
    "fixed",
    "harmed",
)
CONTRASTS = (
    ("image", "median"),
    ("image", "frequency"),
    ("image", "shuffle"),
    ("frequency", "median"),
)


def merge(g, a):
    if not (
        g["rank"] == a["rank"]
        and g["input"] == a["input"]
        and g["blocked"] == a["blocked"]
        and g["available"] == a["available"]
    ):
        raise ValueError("Misaligned grade")
    for k in METHODS:
        r = g["scores"][k]
        s = a["summary"][k]
        if not (
            all(r[t] == s[t] for t in ("hits", "full_rule"))
            and (not r["valid"] or r["matched"] == s["match"])
            and r["joint"] <= r["verified"] <= r["strict"] <= r["t2"]
            and r["peak_um"] <= 10000
        ):
            raise ValueError("Incorrect result")
    return g


def gate(scores, pairs):
    g = {r["method"]: r for r in scores if r["support"] == "all"}
    a, b = g["image"], g["median"]
    (row,) = [
        r
        for r in pairs
        if r["method"] == "image"
        and r["control"] == "median"
        and r["metric"] == "joint"
    ]
    tests = {
        "joint": min(row["lo_ppm"], row["graph_lo"]) > 0,
        "controls": a["joint"] > max(g[k]["joint"] for k in ("frequency", "shuffle")),
        "verified": a["verified"] >= b["verified"],
        "cut": a["t1_fail"] <= b["t1_fail"],
        "iou": a["iou_sum"] >= b["iou_sum"],
        "f1": a["f1_sum"] >= b["f1_sum"],
    }
    return {k: int(v) for k, v in {**tests, "advance": all(tests.values())}.items()}


def tables(rows):
    scores = []
    pairs = []
    transfer = []
    for tag, n in (("all", 500), ("unseen", 111), ("available", 114), ("blocked", 18)):
        g = [
            r
            for r in rows
            if (r[tag] if tag in ("available", "blocked") else tag in r["tags"])
        ]
        if len(g) != n:
            raise ValueError("Lost denominator")
        for k in METHODS:
            cases = [r["scores"][k] for r in g]
            z = {m: sum(v[m] for v in cases) for m in cases[0]}
            z["peak_um"] = max(v["peak_um"] for v in cases)
            z.update(iou_sum=z["iou_ppm"], f1_sum=z["f1_ppm"])
            for m in ("iou_ppm", "f1_ppm", "cd_um"):
                z[m] = round(z[m] / n)
            scores.append({"support": tag, "method": k, "n": n, **z})
    for k, c in CONTRASTS:
        raw = np.array(
            [[r["scores"][k][m] - r["scores"][c][m] for m in ENDPOINTS] for r in rows]
        )
        x = raw.astype(float)
        for j, m in enumerate(ENDPOINTS):
            if m.endswith("_ppm"):
                x[:, j] /= 1e6
        pooled = cluster([r["group"] for r in rows], x)
        for m, col, (avg, lo, hi), p in zip(
            ENDPOINTS, x.T, interval(x), pooled, strict=True
        ):
            if avg != p["delta_ppm"]:
                raise ValueError("Different means")
            pairs.append(
                {
                    "method": k,
                    "control": c,
                    "metric": m,
                    "n": len(rows),
                    "higher": int((col > 0).sum()),
                    "lower": int((col < 0).sum()),
                    "delta_ppm": avg,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                    "groups": p["groups"],
                    "graph_lo": p["lo_ppm"],
                    "graph_hi": p["hi_ppm"],
                }
            )
        for sign in (-1, 0, 1):
            cases = [
                r
                for r in rows
                if r["scores"][k]["full_rule"] - r["scores"][c]["full_rule"] == sign
            ]
            changes = [r["scores"][k]["joint"] - r["scores"][c]["joint"] for r in cases]
            transfer.append(
                {
                    "method": k,
                    "control": c,
                    "change": sign,
                    "n": len(cases),
                    "joint_gain": changes.count(1),
                    "joint_loss": changes.count(-1),
                }
            )
    return {
        "number_scores.csv": scores,
        "number_pairs.csv": pairs,
        "number_transfers.csv": transfer,
        "number_gate.csv": [gate(scores, pairs)],
    }


def run(root, published):
    private(root)
    paths = [root / "number_grade", root / "number_audit"]
    names = ("grade_amount_selector", "audit_amount_selector")
    (a, ai), (b, bi) = [
        inputs(p, "all", name) for p, name in zip(paths, names, strict=True)
    ]
    hashes = [digest(p / "all/done.json") for p in paths]
    if not (
        a["sources"] == b["sources"]
        and hashes[1] == AUDIT
        and a["sources"]["number_projection"] == PROJECTION
        and a["plan"] == b["plan"] == digest(Path("docs/amount-selection.md"))
    ):
        raise ValueError("Changed study")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature((*names, "cluster_plan_rules", "summarize_visual_mates")),
        },
        "sources": hashes,
        "plan": a["plan"],
    }
    rows = [
        merge(checked(paths[0], ai, i), checked(paths[1], bi, i)) for i in range(1, 501)
    ]
    data = tables(rows)
    out = root / "number_report"
    if published:
        prev, _ = inputs(out, "all", Path(__file__).stem)
        if prev != meta or any(
            render(t) != (out / "all" / k).read_bytes()
            or render(t) != (Path("reports") / k).read_bytes()
            for k, t in data.items()
        ):
            raise ValueError("Different results")
        print("Verified amount decisions")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    finish(out, "all", {}, data)
    for k in ("number_scores", "number_pairs", "number_gate"):
        print(render(data[k + ".csv"][:4]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
