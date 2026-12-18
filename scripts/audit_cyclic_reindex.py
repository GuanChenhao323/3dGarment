"""Audit an equivalent cyclic numbering with both frozen and anchored panel costs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from paired_contour_prior import PAIRED, source
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import contour_key, decoded

from sewable.eval.metrics import match_panels
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

PHASE = "2e9c610b88b051ceb2bbfbc8fd79873144db8596dc6bf27526ff7943a820b351"
SOURCES = {
    "phase_audit": "panel_phase",
    "swap_draw": "draw_interface_plans",
    "draw": "draw_conditional_links",
}


def anchor(v):
    values = list(map(tuple, v))
    return min(range(len(v)), key=lambda i: values[i:] + values[:i])


def reindex(p, canonical=False):
    panels = {}
    steps = {}
    for name, q in p.panels.items():
        n = len(q.edges)
        if len(q.vertices) != n or list(map(tuple, q.endpoints)) != [
            (i, (i + 1) % n) for i in range(n)
        ]:
            raise ValueError("Expected simple indexed cycle")
        s = anchor(q.vertices) if canonical else 1
        steps[name] = s

        def rotate(x, s=s):
            return x[s:] + x[:s]

        r = replace(
            q,
            vertices=np.roll(q.vertices, -s, axis=0),
            edges=rotate(q.edges),
            roles=rotate(q.roles),
            sa_mm=rotate(q.sa_mm),
        )
        for i, edge in enumerate(r.edges):
            if not (
                edge is q.edges[(i + s) % n]
                and np.array_equal(r.vertices[i], q.vertices[(i + s) % n])
            ):
                raise ValueError("Changed edge geometry")
        panels[name] = r

    def address(x):
        a, i = x
        return a, (i - steps[a]) % len(panels[a].edges)

    v = replace(
        p,
        panels=panels,
        stitches=[replace(z, a=address(z.a), b=address(z.b)) for z in p.stitches],
    )
    for a, b in zip(p.stitches, v.stitches, strict=True):
        if (
            a.flip != b.flip
            or p.edge(a.a) is not v.edge(b.a)
            or p.edge(a.b) is not v.edge(b.b)
        ):
            raise ValueError("Rewired endpoints")
    if contour_key(*decoded(v)) != contour_key(*decoded(p)):
        raise ValueError("Different signed contours")
    return v


def measure(p, truth, mapping=None):
    gt, graph = truth
    _, info = intent_transfer(p, gt, graph, matching=mapping)
    if info["n_declared"]:
        raise ValueError("Leaked declarations")
    n = info["n_gt_match"]
    return {
        "panels": [v for _, v, _ in info["matching"]["pairs"]],
        "matched": n,
        "complete": int(n == len(p.stitches) == len(gt.stitches)),
    }


def one(task):
    i, root, ref, sig = task
    phase = checked(root / "phase_audit", {f"case_{i:03d}.json": sig["phase_audit"]}, i)
    truth = reference(ref)
    gt = truth[0]
    q = reindex(gt)
    a, b = reindex(gt, True), reindex(q, True)
    if any(
        not np.array_equal(a.panels[k].outline(), b.panels[k].outline())
        for k in a.panels
    ):
        raise ValueError("Canonical panel geometry differs")
    result = {
        "rank": i,
        "input": sig,
        "focus": bool(phase["reason"]),
        "reference": {
            "base": measure(gt, truth),
            "rotate": measure(q, truth),
            "anchor": measure(q, truth, match_panels(b, a)),
        },
    }
    if result["focus"]:

        def get(k):
            if phase["input"][k] != sig[k]:
                raise ValueError("Different generator")
            return checked(root / k, {f"case_{i:03d}.json": sig[k]}, i)

        item = source(get("swap_draw"), get("draw"))
        pred = parse_output(compact(item["drawing"]["geometry"]), "geometry")[0]
        rotated = reindex(pred)
        result["vertical"] = {
            "base": measure(pred, truth),
            "rotate": measure(rotated, truth),
            "anchor": measure(rotated, truth, match_panels(reindex(rotated, True), a)),
        }
        for k in ("reference", "vertical"):
            if result[k]["base"]["matched"] != phase[k][0]["matched"]:
                raise ValueError("Changed score")
    return result


def tables(rows):
    t = []
    for tag, n in (("all", 500), ("focus", 30), ("other", 470)):
        g = [r for r in rows if tag == "all" or r["focus"] == (tag == "focus")]
        if len(g) != n:
            raise ValueError("Cohort changed")
        for k in ("reference", "vertical") if tag == "focus" else ("reference",):
            for method in ("base", "rotate", "anchor"):
                pairs = [(r[k]["base"], r[k][method]) for r in g]
                t.append(
                    {
                        "support": tag,
                        "input": k,
                        "method": method,
                        "n": n,
                        "panel_changes": sum(
                            a["panels"] != b["panels"] for a, b in pairs
                        ),
                        "complete": sum(b["complete"] for a, b in pairs),
                        "matched": sum(b["matched"] for a, b in pairs),
                        "gain": sum(b["complete"] > a["complete"] for a, b in pairs),
                        "loss": sum(b["complete"] < a["complete"] for a, b in pairs),
                    }
                )
    return {"cyclic_reindex.csv": t}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    p = src["phase_audit"][0]
    if not (
        hashes["phase_audit"] == PHASE
        and p["refs"] == digest(refs)
        and digest(paired / "paired.json") == PAIRED
        and all(p["sources"][k] == hashes[k] for k in ("draw", "swap_draw"))
        and p["metrics"]
        == [
            digest(Path("sewable/eval") / name)
            for name in ("metrics.py", "sewability.py")
        ]
    ):
        raise ValueError("Stale audit")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "helpers": {
            **p["helpers"],
            **signature((*SOURCES.values(), "stitch_topology")),
        },
        "plan": digest(Path("docs/cyclic-reindex.md")),
    }
    out = root / "cyclic_reindex"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Different audit")
        print("Verified reindexing summary")
        return
    truth = cohort(paired, refs)
    tasks = [
        (
            i,
            root,
            truth[i - 1],
            {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()},
        )
        for i in (PILOT if first else range(1, 501))
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in pool.map(one, tasks):
            rows.append(r)
            if len(rows) % 50 == 0:
                print("checked", len(rows), flush=True)
    t = {} if first else tables(rows)
    seal(out, stamp, rows, first, t)
    for v in t.values():
        print(render(v).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
