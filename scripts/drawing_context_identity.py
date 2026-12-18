"""Compare actual blind drawing inputs with independently encoded reference actions."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import CLOSE, OPEN, supervision
from audit_stitch_novelty import records
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_exact_witness import direct_stream
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import FIT
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.train import target_of

PLAN = Path("docs/drawing-context-identity.md")
GRADE = "11601a56a55089c7aef6870a7924d3432cbd10b046384edb8ca531eb1358b5ec"
PROJ = "bd21a160268f9250595d4729d65408f83190f2192b31e06dafcfb796aed24c10"
ARMS = ("joint", "program", "geometry")
STAGES = ("graph", "order", "free", "serialization", "operand", "identical")


def panel_keys(obj):
    sizes, seams = obj
    rings = {k: [None] * n for k, n in sizes.items()}
    for u, v, f in seams:
        for side, (a, b) in enumerate(((u, v), (v, u))):
            if rings[a[0]][a[1]] is not None:
                raise ValueError("Duplicate port")
            rings[a[0]][a[1]] = (*b, f, side)
    return rings


def projected(keys, vocab, picks):
    selected = [(k, v[j]) for k, v, j in zip(keys, vocab, picks, strict=True) if j]
    sizes = {a[0]: len(v) for a, v in selected if len(a) == 1}
    seams = []
    for a, v in selected:
        if len(a) != 2:
            continue
        for x, y, f in v:
            u, w = (a[0], x), (a[1], y)
            seams.append((w, u, f % 2) if f >= 2 else (u, w, f % 2))
    return sizes, seams


def strip(tokens):
    return [OPEN + (x - OPEN) % 2 if OPEN <= x < CLOSE else x for x in tokens]


def stage(tokens, ref, z):
    if tokens == ref:
        if not z["exact"]:
            raise ValueError("Identical actions with incompatible contour")
        return "identical"
    if not z["incidence"]:
        return "graph"
    if not z["oriented"]:
        return "order"
    if not z["exact"]:
        return "free"
    return "operand" if strip(tokens) == strip(ref) else "serialization"


def local(p, t):
    def mask(v):
        return tuple(x is not None for x in v)

    both = p.keys() & t.keys()
    return {
        "predicted": len(p),
        "target": len(t),
        "common": len(both),
        "names": int(p.keys() == t.keys()),
        "masks": sum(mask(p[k]) == mask(t[k]) for k in both),
        "local": sum(p[k] == t[k] for k in both),
    }


def analyze(g, d, ref, label, keys, vocab):
    if not (
        d["design"] == ref["design_id"] == label["design_id"]
        and label["split"] == "val"
    ):
        raise ValueError("Wrong rank")
    target = structure(json.loads(ref["geometry_text"]))
    tokens = direct_stream(target)
    if tokens != supervision(json.loads(target_of(label)))[1]:
        raise ValueError("Different training serialization")
    true = panel_keys(target)
    out = {}
    a = g["scores"]["joint"]
    for k in ARMS:
        plan = d["plans"][k]
        pred = projected(keys, vocab, plan["picks"])
        if direct_stream(pred) != plan["actions"]:
            raise ValueError("Different named plan")
        b = g["scores"][k]
        tag = stage(plan["actions"], tokens, b)
        tags = ["all", *(s for s in ("unseen", "novel") if s in g["tags"])]
        if not a["incidence"] and b["incidence"]:
            tags.append("graph_gain")
        if a["complete"] and not b["complete"]:
            tags.append("match_loss")
        out[k] = {
            "stage": tag,
            "tags": tags,
            "counts": {
                **local(panel_keys(pred), true),
                **{
                    m: b[m]
                    for m in (
                        "complete",
                        "verified",
                        "full_rule",
                        "joint",
                        "t1_fail",
                        "over",
                    )
                },
            },
        }
    return out


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Lost rank")
    totals = []
    for k in ARMS:
        subsets = (
            ("all", "unseen", "novel")
            if k == "joint"
            else ("all", "unseen", "novel", "graph_gain", "match_loss")
        )
        for tag in subsets:
            items = [r["results"][k] for r in rows if tag in r["results"][k]["tags"]]
            for j in STAGES:
                a = [v["counts"] for v in items if v["stage"] == j]
                totals.append(
                    {
                        "method": k,
                        "subset": tag,
                        "stage": j,
                        "n": len(a),
                        **{m: sum(x[m] for x in a) for m in items[0]["counts"]},
                    }
                )
    z = [x for x in totals if x["method"] == "program" and x["subset"] == "graph_gain"]
    n = sum(x["n"] - x["complete"] for x in z)
    hits = z[-1]["n"] - z[-1]["complete"]
    if n != 13:
        raise ValueError("Different diagnostic")
    return {
        "drawing_context_stages.csv": totals,
        "drawing_context_gate.csv": [
            {"miss": n, "identical": hits, "geometry": int(hits * 2 >= n)}
        ],
    }


def run(root, paired, refs, first, published):
    private(root)
    pred = root / "single_draft_projection"
    grade = root / "single_draft_grade"
    a, f = inputs(pred, "all", "single_draft_projection")
    b, g = inputs(grade, "all", "grade_single_draft")
    fit = root.parent / "fit/all/done.json"
    spec = read(paired / "paired.json")
    src = paired / "program.val.jsonl"
    if not (
        digest(fit) == FIT
        and digest(src) == spec["val"]["program"]["sha256"]
        and digest(paired / "paired.json") == a["paired"]
        and digest(pred / "all/done.json")
        == PROJ
        == b["sources"]["single_draft_projection"]
        and digest(grade / "all/done.json") == GRADE
        and digest(refs) == spec["val"]["source_sha256"]
    ):
        raise ValueError("Archive mismatch")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "grade": GRADE,
        "projection": PROJ,
        "fit": FIT,
        "paired": a["paired"],
        "plan": digest(PLAN),
        "helpers": signature(
            (
                "anonymous_pattern",
                "edge_program",
                "draw_exact_witness",
                "redraw_drafts",
                "score_coupled_images",
                "boundary_bundles",
                "stitch_topology",
                "marginal_draw",
            )
        ),
    }
    out = root / "drawing_context_identity"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        tables_ = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in tables_.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Results changed")
        print("Verified context identity")
        return
    truth = cohort(paired, refs)
    labels = list(records(src))
    cfg = read(fit)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(pred, f, i)
        v = checked(grade, g, i)
        if v["input"]["single_draft_projection"] != f[name]:
            raise ValueError("Mismatched rank")
        result = analyze(v, d, truth[i - 1], labels[i - 1], cfg["keys"], cfg["vocab"])
        rows.append({"rank": i, "input": [f[name], g[name]], "results": result})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
