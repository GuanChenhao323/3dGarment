"""Check drawing transfer with fixed references and graph-conditioned paired changes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_interface_plans import PLAN, PRED
from draw_port_stream import checked
from grade_interface_swaps import CONTROLS, METHODS
from grade_redraw import (
    DRAW,
    FAIL,
    FLAGS,
    METRICS,
    assess,
    blank,
    cohort,
    reference,
    structure,
)
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from stitch_topology import contour_key
from summarize_visual_mates import interval

SOURCES = {
    "swap_draw": "draw_interface_plans",
    "swap_checked": "grade_interface_swaps",
    "grade_redraw": "grade_redraw",
    "draw": "draw_conditional_links",
}
STRUCTURE = "192f644b33868b77a50c5cb6ba2c439c9b5770a9c4c78bfd4dd139cbd0763dc1"
BASE = "1d1672f29efc16d068ee4553430d806eaa554ca5d2ea44e81886e6ca0174cd9e"
CONTRAST = (
    "complete",
    "t2",
    "strict",
    "verified",
    "joint",
    "exact_verified",
    "exact_joint",
    "iou_ppm",
    "f1_ppm",
)
STAGES = (
    "invalid",
    "incomplete",
    "length",
    "unstable_or_cut",
    "instruction",
    "success",
)


def stage(z):
    if not z["valid"]:
        return "invalid"
    if not z["complete"]:
        return "incomplete"
    if not z["t2"]:
        return "length"
    if not z["verified"]:
        return "unstable_or_cut"
    return "success" if z["joint"] else "instruction"


def evaluate(items, sig, ref):
    a, g, b, d = items
    target = structure(json.loads(ref["geometry_text"]))
    truth = reference(ref)
    i = a["rank"]
    if not (
        a["input"]["swap_plans"] == g["input"][0]
        and a["input"]["draw"] == b["input"]["draw"] == sig["draw"]
        and hashlib.sha256(repr(contour_key(*target)).encode()).hexdigest()
        == g["group"]
        and set(METHODS) == set(a["owners"])
    ):
        raise ValueError("Unpaired plan")
    scores = {"mixed": b["scores"]["joint"]}
    proof = {"mixed": {"owner": "joint"}}
    graph = {k: g["scores"][k]["incidence"] for k in METHODS}
    if i in PILOT:
        old = d["drawings"][d["owners"]["joint"]]["entries"]["separate"]
        if (
            assess(old, ref, truth, target, g["scores"]["mixed"])["scores"]
            != scores["mixed"]
        ):
            raise ValueError("Reference grade drift")
    for k in METHODS:
        owner = a["owners"][k]
        if owner == k and k != "mixed":
            result = assess(
                a["entries"][k]["entries"]["separate"],
                ref,
                truth,
                target,
                g["scores"][k],
            )
            scores[k] = result["scores"]
            proof[k] = result["proof"]
        elif owner is None:
            scores[k] = blank("unsupported")["scores"]
            proof[k] = None
    for k in METHODS:
        if k not in scores:
            owner = a["owners"][k]
            if any(g["scores"][k][f] != g["scores"][owner][f] for f in FLAGS):
                raise ValueError("Mismatched action reuse")
            scores[k] = scores[owner]
            proof[k] = {"owner": owner}
        if scores[k]["valid"] and graph[k] != scores[k]["incidence"]:
            raise ValueError("Changed graph")
    return {
        "rank": i,
        "input": sig,
        "group": g["group"],
        "tags": g["tags"],
        "graph": graph,
        "proof": proof,
        "scores": scores,
    }


def paired(rows):
    keys = [(k, m) for k in CONTROLS for m in CONTRAST]
    x = np.array(
        [
            [r["scores"]["vertical"][m] - r["scores"][k][m] for k, m in keys]
            for r in rows
        ],
        float,
    )
    x /= np.array([1e6 if m.endswith("_ppm") else 1 for k, m in keys])
    groups = cluster([r["group"] for r in rows], x)
    pairs = []
    for (k, m), u, (avg, lo, hi), b in zip(keys, x.T, interval(x), groups, strict=True):
        if avg != b["delta_ppm"] or b["groups"] != 325:
            raise ValueError("Cluster mismatch")
        pairs.append(
            {
                "control": k,
                "metric": m,
                "higher": int(sum(u > 0)),
                "lower": int(sum(u < 0)),
                "delta_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
                "group_lo": b["lo_ppm"],
                "group_hi": b["hi_ppm"],
            }
        )
    return pairs


def gate(scores, pairs):
    def v(k, m, tag="all"):
        (r,) = [r for r in scores if r["method"] == k and r["support"] == tag]
        return r[m]

    controls = ("local", "mixed", "replay")
    (b,) = [r for r in pairs if r["control"] == "replay" and r["metric"] == "verified"]
    ci = min(b["lo_ppm"], b["group_lo"])
    lead = v("vertical", "verified") - max(v(k, "verified") for k in controls)
    joint = v("vertical", "joint") - max(v(k, "joint") for k in controls)
    fidelity = min(
        r["delta_ppm"]
        for r in pairs
        if r["control"] in controls and r["metric"] in ("iou_ppm", "f1_ppm")
    )
    novel = v("vertical", "incidence_verified", "novel")
    return {
        "lower_ppm": ci,
        "lead": lead,
        "joint": joint,
        "worst_ppm": fidelity,
        "novel": novel,
        "advance": int(ci > 0 and lead > 0 and joint >= 0 and fidelity >= -5000),
    }


def changes(rows):
    transfers = []
    for k in CONTROLS:
        for left, right, label in [
            (1, 0, "gain"),
            (0, 1, "loss"),
            (1, 1, "both"),
            (0, 0, "neither"),
        ]:
            g = [
                r
                for r in rows
                if (r["graph"]["vertical"], r["graph"][k]) == (left, right)
            ]
            data = {"control": k, "graph": label, "n": len(g)}
            for a, name in [("vertical", "vertical"), (k, "control")]:
                z = [r["scores"][a] for r in g]
                for m in ("complete", "verified", "joint"):
                    data[name + "_" + m] = sum(s[m] for s in z)
                for m in STAGES:
                    data[name + "_" + m] = sum(stage(s) == m for s in z)
            transfers.append(data)
    return transfers


def tables(rows):
    scores = []
    for tag, n in (("all", 500), ("novel", 42), ("unseen", 111)):
        g = [r for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Cohort drift")
        for k in METHODS:
            z = [r["scores"][k] for r in g]
            a = {
                m: sum(s[m] for s in z) for m in (*METRICS, *FAIL, "incidence_verified")
            }
            if (
                sum(
                    a[m] for m in (*FAIL, "valid", "relation_rejected", "solver_failed")
                )
                != n
            ):
                raise ValueError("Uncounted rejection")
            for m in ("iou_ppm", "f1_ppm"):
                a[m] = round(a[m] / n)
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    "graph": sum(r["graph"][k] for r in g),
                    **a,
                }
            )
    pairs = paired(rows)
    return {
        "swap_draw_scores.csv": scores,
        "swap_draw_pairs.csv": pairs,
        "swap_draw_changes.csv": changes(rows),
        "swap_draw_gate.csv": [gate(scores, pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    a = src["swap_draw"][0]
    g = src["swap_checked"][0]
    if not (
        hashes["swap_checked"] == STRUCTURE
        and hashes["grade_redraw"] == BASE
        and a["sources"]["draw"] == hashes["draw"] == DRAW
        and a["sources"]["swap_plans"] == g["pred"] == PRED
        and digest(refs) == g["refs"]
        and a["plan"] == digest(PLAN)
        and digest(paired / "paired.json")
        == "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"
    ):
        raise ValueError("Changed comparison")
    out = root / "swap_transfer"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "helpers": {
            **a["helpers"],
            **g["helpers"],
            **src["grade_redraw"][0]["helpers"],
            **signature((*SOURCES.values(), "grade_cone", "grade_neutral_joint")),
        },
        "plan": a["plan"],
    }
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Stale table")
        rows = [checked(out, idx, i) for i in range(1, 501)]
        for row in rows:
            i = row["rank"]
            if row["input"] != {
                k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()
            }:
                raise ValueError("Stale pair")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Different scores")
        print("Verified drawing tables from 500 sealed assessments")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(evaluate(items, sig, truth[i - 1]))
        if i % 50 == 0:
            print("checked", i, flush=True)
    t = {} if first else tables(rows)
    seal(out, meta, rows, first, t)
    for v in t.values():
        print(render(v[:5]).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
