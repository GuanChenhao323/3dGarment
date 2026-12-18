"""Factor exact-plan panel correspondence into perimeter and normalized geometry."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_exact_witness import pairs, store_rows
from draw_port_stream import checked
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import matched_ops, parse_output, reference
from score_stitch_vertex import compare
from seam_fragments import signature
from stitch_topology import structure
from witness_closure import ARMS, supplied

from sewable.core.geometry import Arc
from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/witness-dimensions.md")
EXTRA = ("global", "size", "shift", "order", "shape", "both")
FILES = {
    "witness_closure": "witness_closure",
    "exact_witness": "draw_exact_witness",
    "exact_witness_grade": "grade_exact_witness",
    "full_incidence": "full_incidence",
}
LOCK = (
    "3867676eaeb7ad91313eabb1314da772271bab02d3b7a45871eee852259182e4",
    "d2ebe5c3ee3480eef4d8129c8af36bee100b90ce5ffa3ab1d44492f48e169314",
    "fcbb886cdf640b88ef80f3a37abb5714a6059485044fd21fb270ce89fa2017a3",
)


def perimeter(panel):
    return sum(e.length() for e in panel.edges)


def scaled(panel, ratio, name):
    if not 0 < ratio < np.inf:
        raise ValueError("Nonpositive ratio")
    q = panel.copy()
    q.name = name
    q.vertices *= ratio
    for edge in q.edges:
        edge.pts = [v * ratio for v in edge.pts]
        if isinstance(edge, Arc):
            edge.radius *= ratio
    q.sync_edges()
    if not np.isclose(perimeter(q), perimeter(panel) * ratio, rtol=1e-6, atol=1e-4):
        raise ValueError("Scale mismatch")
    return q


def ratios(a, b):
    ranked = np.empty_like(a, dtype=float)
    ranked[np.argsort(b, kind="stable")] = np.sort(a)
    return {
        "global": np.full(len(a), sum(b) / sum(a)),
        "size": b / a,
        "shift": np.roll(b / a, 1),
        "order": ranked / a,
        "shape": a / b,
        "both": np.ones(len(a)),
    }


def hybrids(p, gt, names):
    a = np.array([perimeter(v) for v in p.panels.values()])
    b = np.array([perimeter(gt.panels[names[k]]) for k in p.panels])
    if np.min(a) <= 0 or np.min(b) <= 0:
        raise ValueError("Degenerate panel")
    for mode, rr in ratios(a, b).items():
        q = p.copy()
        for (k, v), r in zip(p.panels.items(), rr, strict=True):
            src = gt.panels[names[k]] if mode in ("shape", "both") else v
            if len(src.edges) != len(v.edges):
                raise ValueError("Different plan")
            q.panels[k] = scaled(src, r, k)
        yield mode, q


def incidence(p, names):
    return Counter(tuple(sorted((names[s.a[0]], names[s.b[0]]))) for s in p.stitches)


def assess(p, gt, g, names, ops):
    shape = panel_iou_cd(p, gt)
    f = stitch_f1(p, gt, matching=shape)
    grade, info = intent_transfer(p, gt, g, matching=shape)
    assigned = {a: b for a, b, _ in shape["matching"]["pairs"]}
    actual = matched_ops(grade)
    if (
        not len(assigned) == len(p.panels) == len(gt.panels)
        or not len(actual) == info["n_gt_match"] == f["tp"]
    ):
        raise ValueError("Assignment mismatch")
    n = len(gt.stitches)
    if not n == len(p.stitches) == len(ops) > 0:
        raise ValueError("Lost stitch")
    changed = sum(assigned[k] != v for k, v in names.items())
    intact = incidence(p, assigned) == incidence(p, names)
    complete = int(len(actual) == n)
    if complete and not intact:
        raise ValueError("Lost incidence")
    cut = int(bool(failures(p)))
    bad = len(compare(p, ops))
    return {
        "complete": complete,
        "cut": cut,
        "cut_complete": complete * (1 - cut),
        "supplied_over": bad,
        "supplied_pass": int(not bad),
        "matched": len(actual),
        "seams": n,
        "over": len(compare(p, actual)),
        "panels": len(names),
        "swapped": changed,
        "panel_failure": int(not intact),
        "edge_failure": int(intact and not complete),
        "local_swap": int(0 < changed <= 2),
        "diffuse_swap": int(changed > 2),
        "iou_ppm": round(shape["iou_mean"] * 1e6),
        "f1_ppm": round(f["f1"] * 1e6),
        "cd_um": round(shape["cd_mm_mean"] * 1000),
    }


def evaluate(items, ref):
    w, a, h, _ = items
    gt, g = reference(ref)
    target = structure(json.loads(ref["geometry_text"]))
    codes, mapping = supplied(a["actions"]["direct"], target, expected(gt, g))
    if codes != w["rules"]["declared"]:
        raise ValueError("Wrong declarations")
    names = {u: v for (u, i), (v, j) in mapping.items() if i == j == 0}
    obj = w["drawings"]["predicted"]["geometry"]
    ops = expand(obj, codes)
    s = {}
    for m in ARMS:
        d = w["drawings"][m]
        if d["status"] != "ok" or structure(d["geometry"]) != structure(obj):
            raise ValueError("Unsealed drawing")
        p = parse_output(compact(d["geometry"]), "geometry")[0]
        s[m] = assess(p, gt, g, names, ops)
        if (
            s[m]["supplied_over"] != w["scores"][m]["over"]
            or s[m]["cut"] != w["scores"][m]["cut"]
        ):
            raise ValueError("Changed residuals")
        if m == "predicted":
            if s[m]["complete"] != h["scores"]["direct"]["complete"]:
                raise ValueError("Changed match")
            for k, q in hybrids(p, gt, names):
                s[k] = assess(q, gt, g, names, ops)
    return s


def tables(rows):
    total = []
    for flag, tag in ((True, "novel"), (False, "familiar")):
        group = [r["scores"] for r in rows if r["novel"] == flag]
        if len(group) != 42:
            raise ValueError("Missing input")
        for m in (*ARMS, *EXTRA):
            z = {k: sum(r[m][k] for r in group) for k in group[0][m]}
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                z[k] = round(z[k] / len(group))
            for b in ("predicted", "global", "size", "shape"):
                delta = [r[m]["complete"] - r[b]["complete"] for r in group]
                z[b + "_gained"] = sum(v > 0 for v in delta)
                z[b + "_lost"] = sum(v < 0 for v in delta)
            if z["complete"] + z["panel_failure"] + z["edge_failure"] != len(group):
                raise ValueError("Invalid partition")
            total.append(dict(support=tag, method=m, n=len(group), **z))
    return {"dimensions_scores.csv": total}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in FILES}
    m = src["exact_witness"][0]
    if (
        tuple(hashes.values())[:3] != LOCK
        or digest(refs) != m["refs"]
        or digest(paired / "paired.json") != m["paired"]
        or src["witness_closure"][0]["sources"]["full_incidence"]
        != hashes["full_incidence"]
    ):
        raise ValueError("Wrong source")
    out = root / "witness_dimensions"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "sources": hashes,
        "helpers": {
            **src["exact_witness_grade"][0]["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "score_stitch_vertex",
                    "score_rule_recovery",
                    "guard_cut_geometry",
                    "check_plan_evidence",
                )
            ),
        },
        "modules": {
            k: digest(Path("sewable") / (k + ".py"))
            for k in (
                "core/geometry",
                "core/pattern",
                "eval/metrics",
                "eval/sewability",
                "gen/stitch_program",
            )
        },
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed protocol")
    truth = cohort(paired, refs)
    order = pairs(root, src["full_incidence"][1], truth)
    rows = []
    for j, (u, v) in enumerate(order[:2] if first else order):
        for i in (u, v):
            name = f"case_{i:03d}.json"
            items = [checked(root / k, f, i) for k, (_, f) in src.items()]
            sig = {k: f[name] for k, (_, f) in src.items()}
            if (
                items[0]["input"]["exact_witness"] != sig["exact_witness"]
                or items[2]["input"]["exact_witness"] != sig["exact_witness"]
                or any(item["novel"] != (i == u) for item in items[:3])
            ):
                raise ValueError("Wrong parent")
            row = {
                "rank": i,
                "input": sig,
                "novel": i == u,
                "scores": evaluate(items, truth[i - 1]),
            }
            if published and checked(out, idx, i) != {
                **row,
                "source": digest(out / "protocol.json"),
            }:
                raise ValueError("Replay mismatch")
            rows.append(row)
        if first or (j + 1) % 10 == 0:
            print("pairs", j + 1, flush=True)
    report = {} if first else tables(rows)
    if not published:
        store_rows(out, stamp, rows, first, report)
    for k, v in report.items():
        if (
            published
            and not render(v)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Report mismatch")
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
