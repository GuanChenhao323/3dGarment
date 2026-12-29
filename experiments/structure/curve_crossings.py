"""Cross vertex sources and edge descriptions in millimetres at supplied addresses."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from sewable.eval import metrics
from sewable.gen import schema
from sewable.gen.stitch_program import expand

SPEC = Path("docs/curve-crossings.md")
STUDY = "curve_crossings"
ARCHIVES = {
    "novel_realization": "bee909ba7101b958e50aac5410d4534a0978009c45591a7e4c2a61e9ed3a5ce6",
    "feedback_trace": "d978dff207af1661aac7673e0ba779a2aa32ce31e93f4c2739e07e69f4ee0026",
}
MODES = (
    "raw",
    "raw_line",
    "solved",
    "solved_line",
    "solved_true",
    "true_solved",
    "true_line",
    "true",
)
CROSS = "self_intersection"


def token(e):
    if isinstance(e, schema.Arc):
        return ["arc", float(schema.arc_sagitta(e))]
    if isinstance(e, schema.QuadBezier):
        return ["quad", (e.pts[1] - 0.5 * (e.start + e.end)).tolist()]
    if isinstance(e, schema.CubicBezier):
        return ["cubic", (e.pts[1] - e.start).tolist(), (e.pts[2] - e.end).tolist()]
    if not isinstance(e, schema.Line):
        raise TypeError("Unknown curve")
    return ["line"]


def mix(vertices, curves):
    out = vertices.copy()
    if curves is not None and set(out.panels) != set(curves.panels):
        raise ValueError("Missing panel")
    for name, p in out.panels.items():
        src = None if curves is None else curves.panels[name]
        if src is not None and list(src.endpoints) != list(p.endpoints):
            raise ValueError("Different cyclic order")
        for j, (a, b) in enumerate(p.endpoints):
            t = token(src.edges[j]) if src is not None else ["line"]
            e = schema._decode_edge(t, p.vertices[a], p.vertices[b])
            if not np.isfinite(e.length()):
                raise ValueError("Invalid exchange")
            p.edges[j] = e
    return out


def measure(p, gt, ops):
    from experiments.structure import feedback_trace as prev

    issues = prev.failures(p)
    bad = prev.src.bad(p, ops)
    match = metrics.match_panels(p, gt)
    f = metrics.stitch_f1(p, gt, matching=match)
    n = len(ops)
    return {
        "issues": issues,
        "missed": bad,
        "flags": sorted({a for a, t, *_ in issues if t == CROSS}),
        "n": 1,
        "panels": len(p.panels),
        "seams": n,
        "cross": int(any(t == CROSS for _, t, *_ in issues)),
        "spikes": sum(t == "spike" for _, t, *_ in issues),
        "clockwise": sum(t == "orientation_cw" for _, t, *_ in issues),
        "cut_fail": int(bool(issues)),
        "bad": len(bad),
        "address": int(not bad),
        "address_cut": int(not issues and not bad),
        "hits": f["tp"],
        "complete": int(f["tp"] == n),
        "f1_ppm": round(f["f1"] * 1e6),
    }


def restore_case(hist, ref):
    from experiments.structure import feedback_trace as prev

    g, t, codes = prev.src.supplied(ref)
    batch = hist["generated"]
    if t != hist["actions"] or codes != batch["rules"]["declared"]:
        raise ValueError("Changed program")
    record = prev.check.entry(batch, "coupled_declared")
    raw = prev.parsed(record["drawing"]["geometry"])
    solved = prev.restore(raw, **record["solutions"]["declared"]["step"])
    return (
        raw,
        solved,
        prev.parsed(g),
        prev.src.audit.reference(ref)[0],
        expand(g, codes),
    )


def evaluate(items, sig, ref):
    hist, old = items
    if (
        old["novel"] != hist["novel"]
        or old["input"]["novel_realization"] != sig["novel_realization"]
    ):
        raise ValueError("Rank changed")
    if not hist["novel"]:
        return {"novel": 0}
    raw, q, g, gt, ops = restore_case(hist, ref)
    arms = (raw, mix(raw, None), q, mix(q, None), mix(q, g), mix(g, q), mix(g, None), g)
    z = {k: measure(p, gt, ops) for k, p in zip(MODES, arms, strict=True)}
    if (
        z["solved"]["issues"] != old["supplied"]["coupled"]
        or z["true"]["issues"] != old["target"]
        or z["true"]["missed"] != hist["target_bad"]
    ):
        raise ValueError("Failed T1 or source replay")
    for a, stage in (("raw", "raw"), ("solved", "final")):
        base = hist["scores"]["coupled_declared"][stage]
        if (
            base["t1_fail"] != z[a]["cut_fail"]
            or base["bad_address"] != z[a]["bad"]
            or base["f1_ppm"] != z[a]["f1_ppm"]
        ):
            raise ValueError("Different S274 grade")
    return {"novel": 1, "scores": z}


def tables(rows):
    seq = [r["scores"] for r in rows if r["novel"]]
    if len(rows) != 500 or len(seq) != 42:
        raise ValueError("Denominator")
    out = []
    for m in MODES:
        counter = Counter()
        for s in seq:
            a = set(s["solved"]["flags"])
            b = set(s[m]["flags"])
            counter.update({k: v for k, v in s[m].items() if isinstance(v, int)})
            counter.update(
                cross_panels=len(b),
                kept=len(a & b),
                introduced=len(b - a),
                removed=len(a - b),
            )
        out.append({"mode": m, **counter})
    if out[2]["cross_panels"] != 25:
        raise ValueError("Changed solved cohort")
    summary = []
    for line in (0, 1):
        for ref_curve in (0, 1):
            for ref_vertex in (0, 1):
                ms = ("solved_line", "solved_true", "true_solved")
                key = (line, ref_curve, ref_vertex)
                counts = [
                    sum(
                        tuple(int(name in s[m]["flags"]) for m in ms) == key
                        for name in s["solved"]["flags"]
                    )
                    for s in seq
                ]
                summary.append(
                    {
                        "line": line,
                        "ref_curve": ref_curve,
                        "ref_vertex": ref_vertex,
                        "panels": sum(counts),
                        "designs": sum(bool(v) for v in counts),
                    }
                )
    return {"curve_crossings.csv": out, "curve_crossing_overlap.csv": summary}


def run(root, paired, refs, full, published):
    from predict_stitch_program import digest, read
    from seam_fragments import signature

    from experiments.structure import feedback_trace as prev

    cfg = read(root / prev.src.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(prev.src.__file__))
        or cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong archive")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "modules": [digest(Path(m.__file__)) for m in (prev, metrics, schema)],
        "helpers": signature(("free_boundary_lengths", "guard_cut_geometry")),
    }
    store = prev.src.store
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)

    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
