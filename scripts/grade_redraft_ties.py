"""Reconcile tie decisions to verified outputs and certify finite selector bounds."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from break_redraft_ties import PICKS, PLAN, POLICIES, decide
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_paired_redraft import TEST, get, totals
from paired_endpoint import DEVELOPMENT, cohort, locked
from paired_endpoint import PLAN as SOURCE
from paired_program_peers import archive
from predict_stitch_program import collect, digest
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import contour_key
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

GRADE = "4d7eaa62834e565b41aa90524dc015a14b7764d3475a226897ab645458b901d8"
TIES = "cd3719bb8ce32466aea4af556ce9cfd82b6f9fc67b60e28566dc2f195d43006f"
METHODS = (
    "G",
    "E",
    "native",
    "native_alt",
    "native_min",
    "native_max",
    "lookup",
    "lookup_alt",
    "lookup_min",
    "lookup_max",
)
PAIRS = [
    ("native_min", c)
    for c in ("G", "E", "native", "native_alt", "native_max", "lookup_min")
] + [("lookup_min", c) for c in ("lookup", "lookup_alt", "lookup_max")]


def bounds(rows, policy, metric):
    groups = defaultdict(lambda: [0, 0])
    fine = defaultdict(lambda: [0, 0])
    union = 0
    for r in rows:
        key = tuple(r["flags"][policy])
        v = [get(r, k)[metric] for k in ("G", POLICIES[policy])]
        union += max(v)
        for counts in (groups[key[:2]], fine[key]):
            counts[0] += v[0]
            counts[1] += v[1]
    base = sum(map(max, groups.values()))
    refined = sum(map(max, fine.values()))
    if not base <= refined <= union:
        raise ValueError("Invalid partition")
    return {
        "policy": policy,
        "metric": metric,
        "flags": base,
        "motion": refined,
        "union": union,
        "less_than_half": int(2 * (refined - base) < union - base),
    }


def trace(rows):
    out = []
    for policy, b in POLICIES.items():
        for m in ("verified", "joint"):
            counts = defaultdict(lambda: [0, 0, 0, 0])
            for r in rows:
                x, y, order = r["flags"][policy]
                if x == y == 2:
                    a, c = get(r, "G")[m], get(r, b)[m]
                    counts[order, r["same"]][a + 2 * c] += 1
            for (order, same), (neither, g, p, both) in sorted(counts.items()):
                out.append(
                    {
                        "policy": policy,
                        "metric": m,
                        "order": order,
                        "same_topology": same,
                        "neither": neither,
                        "G_only": g,
                        "program_only": p,
                        "both": both,
                    }
                )
    return out


def comparisons(rows):
    keys = [(a, b, m) for a, b in PAIRS for m in TEST]
    delta = np.array(
        [
            [
                (get(r, a)[m] - get(r, b)[m]) / (1e6 if m.endswith("_ppm") else 1)
                for a, b, m in keys
            ]
            for r in rows
        ]
    )
    by_group = cluster([r["group"] for r in rows], delta)
    out = []
    for (a, b, m), v, (avg, lo, hi), g in zip(
        keys, delta.T, interval(delta), by_group, strict=True
    ):
        if g["groups"] != 325 or g["delta_ppm"] != avg:
            raise ValueError("Cluster drift")
        out.append(
            {
                "method": a,
                "control": b,
                "metric": m,
                "higher": int(sum(v > 0)),
                "lower": int(sum(v < 0)),
                "delta_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
                "group_lo": g["lo_ppm"],
                "group_hi": g["hi_ppm"],
            }
        )
    return out


def tables(rows):
    scores = []
    for tag, n in (("all", 500), ("novel", 42), ("unseen", 111)):
        cases = [r for r in rows if tag == "all" or r[tag]]
        if len(cases) != n:
            raise ValueError("Missing designs")
        scores.extend(totals(cases, tag, k) for k in METHODS)
    pairs = comparisons(rows)
    d = {r["method"]: r for r in scores if r["support"] == "all"}
    c = d["native_min"]
    controls = [d[k] for k in ("G", "E", "lookup_min")]
    both = [*controls, d["native"], d["native_alt"]]
    lower = min(
        min(p["lo_ppm"], p["group_lo"])
        for p in pairs
        if p["control"] == "lookup_min" and p["metric"] == "verified"
    )
    ok = (
        lower > 0
        and all(
            c["verified"] > b["verified"] and c["joint"] >= b["joint"] for b in both
        )
        and all(
            c["t1_fail"] <= b["t1_fail"]
            and all(c[m] + 5000 >= b[m] for m in ("iou_ppm", "f1_ppm"))
            for b in controls
        )
    )
    diagnostic = [
        bounds(rows, k, m)
        for k in POLICIES
        for m in ("complete", "t2", "strict", "verified", "joint")
    ]
    return {
        "tie_scores.csv": scores,
        "tie_pairs.csv": pairs,
        "tie_bound.csv": diagnostic,
        "tie_trace.csv": trace(rows),
        "tie_gate.csv": [
            {
                "lower_ppm": lower,
                "advance": int(ok),
                "novel": sum(
                    get(r, "native_min")["verified"] for r in rows if r["novel"]
                ),
            }
        ],
    }


def run(val, root, first, published):
    seal = locked(val / "graded.json", DEVELOPMENT)
    data = locked(val / "inputs.json", locked(val / "plan.json", SOURCE)["inputs"])
    cohort(data, "val", 500)
    proof = locked(val / "grade/protocol.json", seal["protocol"])
    texts = {}
    for j, a in enumerate(("geometry", "program")):
        spec, txt = collect(val, a, data)
        if (
            spec != proof[a]
            or hashlib.sha256(compact(txt).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Wrong generations")
        texts[a] = txt
    sources = [
        ("redraft_select", "select_paired_redraft", PICKS),
        ("redraft_grade", "grade_paired_redraft", GRADE),
        ("redraft_motion", "break_redraft_ties", TIES),
    ]
    idx = []
    for folder, code, h in sources:
        if digest(root / folder / "all/done.json") != h:
            raise ValueError("Changed decisions")
        meta, files = inputs(root / folder, "all", code)
        idx.append(files)
    if meta["plan"] != digest(PLAN):
        raise ValueError("Decision changed")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": [PICKS, GRADE, TIES, DEVELOPMENT],
        "helpers": signature(
            (
                "break_redraft_ties",
                "grade_paired_redraft",
                "select_by_draft",
                "stitch_topology",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "paired_program_peers",
                "paired_endpoint",
                "compare_vertex_transfer",
                "draw_port_stream",
                "predict_stitch_program",
                "check_plan_evidence",
            )
        ),
    }
    out = root / "redraft_motion_grade"

    def evaluate(i, name):
        p, g, t = [
            checked(root / f, df, i) for (f, _, _), df in zip(sources, idx, strict=True)
        ]
        sig = [df[name] for df in idx]
        if not (
            sig[0] == t["input"] == g["input"][2]
            and p["choices"] == g["choices"]
            and decide(p["states"]) == {k: t[k] for k in ("flags", "choices")}
        ):
            raise ValueError("Mismatched choices")
        same = -1
        if any(v[:2] == [2, 2] for v in t["flags"].values()):
            a, b = [contour_key(*draft(txt[i - 1], arm)) for arm, txt in texts.items()]
            same = int(a == b)
        return {
            **{k: g[k] for k in ("scores", "group", "novel", "unseen")},
            "input": sig,
            "same": same,
            "flags": t["flags"],
            "choices": t["choices"],
        }

    if published:
        old, df = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, df, i) for i in range(1, 501)]
        if old != stamp or any(
            r
            != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **evaluate(i, f"case_{i:03d}.json"),
            }
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Evidence changed")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Changed tables")
        print("Verified motion decisions and bounds")
        return
    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
