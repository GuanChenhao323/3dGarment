"""Independent centered geometry measurements on common predicted panel rings."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from panel_chord_transfer import METHODS, PLAN, array, centered, panel_keys, radius
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

FIELDS = ("vertex", "chord", "radius", "unit")
GROUPS = (
    "all",
    "identical",
    "different",
    "graph_gain",
    "gain_miss",
    "identical_miss",
    "novel",
)
CONTEXT = "fdea2607b9a23a1442525f21dc3e4bc7201da843b61052236c29e22ed9a4fdf3"


def measure(x, y):
    def lengths(v):
        return np.linalg.norm(np.roll(v, -1, axis=0) - v, axis=1)

    u, v = centered(x), centered(y)
    a, b = radius(x), radius(y)
    if u.shape != v.shape or min(a, b) <= 0:
        raise ValueError("Incompatible rings")
    return {
        "vertex": float(np.linalg.norm(u - v, axis=1).mean()),
        "chord": float(np.abs(lengths(u) - lengths(v)).mean()),
        "radius": abs(a - b),
        "unit": float(np.linalg.norm(u / a - v / b, axis=1).mean()),
    }


def improves(x, proposal, target):
    return int(
        np.sum((centered(proposal) - centered(x)) * (centered(target) - centered(x)))
        > 1e-9
    )


def grade(p, c, ref):
    if (
        p["design"] != ref["design_id"]
        or c["input"][0] != p["input"]["single_draft_projection"]
    ):
        raise ValueError("Wrong input")
    context = c["results"]["program"]
    info = context["counts"]
    g = json.loads(ref["geometry_text"])
    truth = panel_keys(structure(g))
    labels = {p["name"]: array(p["verts"]) for p in g["panels"]}
    good = {
        k
        for k, v in p["rings"].items()
        if truth.get(k) == [tuple(x) if x else None for x in v]
    }
    if (
        len(good) != info["local"]
        or not set(p["candidates"]) <= set(p["eligible"]) <= p["rings"].keys()
    ):
        raise ValueError("Panel eligibility changed")
    same = context["stage"] == "identical"
    tags = ["all", "identical" if same else "different"]
    if "graph_gain" in context["tags"]:
        tags.append("graph_gain")
        if not info["complete"]:
            tags.append("gain_miss")
    if "novel" in context["tags"]:
        tags.append("novel")
    if same and not info["complete"]:
        tags.append("identical_miss")
    panels = []
    for k, item in p["candidates"].items():
        if k not in good:
            continue
        if item["source"] == p["rank"]:
            raise ValueError("Self shift")
        v = {m: array(item["vertices"][m]) for m in METHODS}
        target = labels[k]
        panels.append(
            {
                "key": k,
                "metrics": {m: measure(x, target) for m, x in v.items()},
                "positive": {
                    m: improves(v["original"], v[m], target)
                    for m in ("aligned", "shift")
                },
            }
        )
    flags = {
        "valid_draft": p["valid"],
        "predicted": len(p["rings"]),
        "eligible": len(p["eligible"]),
        "repeat": len(p["candidates"]),
        "correct_local": len(good),
        "scored": len(panels),
        "different_source": int(bool(p["candidates"])),
    }
    return {"tags": tags, "flags": flags, "panels": panels}


def mean(r, k, m):
    return np.mean([p["metrics"][k][m] for p in r["panels"]])


def decision(means):
    a = means["aligned"]
    return int(
        a["vertex"] < min(means[k]["vertex"] for k in ("original", "shift"))
        and a["chord"] <= means["original"]["chord"]
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Lost cases")
    counts = []
    metrics = []
    contrasts = []
    for tag in GROUPS:
        g = [r for r in rows if tag in r["tags"]]
        use = [r for r in g if r["panels"]]
        d = {k: sum(r["flags"][k] for r in g) for k in rows[0]["flags"]}
        counts.append(
            {
                "support": tag,
                "n": len(g),
                **d,
                "designs": len(use),
                **{
                    k + "_positive": sum(
                        p["positive"][k] for r in use for p in r["panels"]
                    )
                    for k in ("aligned", "shift")
                },
            }
        )
        if not use:
            if tag == "all":
                raise ValueError("No score")
            continue
        means = {}
        for k in METHODS:
            means[k] = {m: float(np.mean([mean(r, k, m) for r in use])) for m in FIELDS}
            metrics.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(use),
                    **{
                        m + ("_ppm" if m == "unit" else "_um"): round(
                            v * (1e6 if m == "unit" else 1e3)
                        )
                        for m, v in means[k].items()
                    },
                }
            )
        if tag == "all":
            gate = decision(means)
        keys = [(b, m) for b in ("original", "shift", "scale") for m in FIELDS]
        delta = np.array(
            [[mean(r, "aligned", m) - mean(r, b, m) for b, m in keys] for r in use]
        )
        for (b, m), x, (avg, lo, hi) in zip(
            keys, delta.T, interval(delta), strict=True
        ):
            contrasts.append(
                {
                    "support": tag,
                    "control": b,
                    "metric": m,
                    "n": len(use),
                    "better": int(sum(x < -1.0e-9)),
                    "worse": int(sum(x > 1.0e-9)),
                    "mean_micro": int(avg),
                    "lo": int(lo),
                    "hi": int(hi),
                }
            )
    return {
        "panel_chord_coverage.csv": counts,
        "panel_chord_errors.csv": metrics,
        "panel_chord_contrasts.csv": contrasts,
        "panel_chord_gate.csv": [{"advance": gate}],
    }


def run(root, paired, refs, first, published):
    private(root)
    base = root / "panel_chord_transfer"
    ctx = root / "drawing_context_identity"
    m, f = inputs(base, "all", "panel_chord_transfer")
    c, ff = inputs(ctx, "all", "drawing_context_identity")
    h = digest(base / "all/done.json")
    if not (
        m["plan"] == digest(PLAN)
        and c["paired"] == digest(paired / "paired.json")
        and digest(ctx / "all/done.json") == CONTEXT
        and h == "b5589b017e850d8396db4430147699d77a5aa95f125b0222fb578e828aca2b30"
    ):
        raise ValueError("Archive changed")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "base": h,
        "context": CONTEXT,
        "plan": digest(PLAN),
        "refs": digest(refs),
        "helpers": signature(
            (
                "panel_chord_transfer",
                "drawing_context_identity",
                "score_coupled_images",
                "stitch_topology",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
    }
    out = root / "panel_chord_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different output")
        print("Verified panel geometry")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = grade(checked(base, f, i), checked(ctx, ff, i), truth[i - 1])
        rows.append({"rank": i, "input": [f[name], ff[name]], **data})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
