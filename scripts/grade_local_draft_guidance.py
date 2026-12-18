"""Independent structure, displacement of named slots, and 8B correspondence ceilings."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_slot_incidence import graph, isomorphic, reference, trace
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_presence_mass import REGIONS, evaluate
from grade_redraw import CROSS
from local_draft_guidance import ARMS, PLAN, PLANS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature
from summarize_visual_mates import interval

SOURCES = {
    "local_draft_guidance": "local_draft_guidance",
    "plans": "plan_conditional_links",
    "seam_multiplicity": "seam_multiplicity",
    "topology": "grade_conditional_links",
    "cross_generator": "cross_generator_coverage",
    "redraw_drafts": "redraw_drafts",
}
METRICS = (
    "valid",
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "changed",
    "selected_correct",
)
VOTES = ("votes", "missing", "before", "after")
STAGES = (
    "rejected",
    "panel_count",
    "stitch_count",
    "neighbors",
    "multiplicity",
    "feasible",
)


def core(data):
    g = graph(data)
    g.remove_nodes_from([p for p in g if g.degree(p) == 0])
    return g


def blockage(data, target):
    if data is None:
        return "rejected"
    a, b = core(data), core(target)
    if len(a) != len(b):
        return "panel_count"
    if len(data[1]) != len(target[1]):
        return "stitch_count"
    if not isomorphic(a, b):
        import networkx as nx

        return "multiplicity" if nx.is_isomorphic(a, b) else "neighbors"
    return "feasible"


def slots(obj, names=None):
    sizes, stitches = obj
    if names is None:
        lookup = {p: p for p in sizes}
    else:
        if len(names) != len(sizes) or sorted(set(names)) != names:
            raise ValueError("Inconsistent slot order")
        lookup = dict(enumerate(names))
    masks = {p: [0] * n for p, n in sizes.items()}
    pairs = defaultdict(list)
    for u, v, f in stitches:
        (a, i), (b, j) = sorted([u, v], key=lambda t: (lookup[t[0]], t[1]))
        if masks[a][i] or masks[b][j]:
            raise ValueError("Repeated port")
        masks[a][i] = masks[b][j] = 1
        pairs[lookup[a], lookup[b]].append((i, j, int(f)))
    return {(lookup[p],): tuple(v) for p, v in masks.items()} | {
        k: tuple(sorted(v)) for k, v in pairs.items()
    }


def changes(a, b, target):
    out = {}
    for n, tag in ((1, "panel"), (2, "link")):
        keys = [k for k in a.keys() | b.keys() if len(k) == n and a.get(k) != b.get(k)]
        out[tag + "_changed"] = len(keys)
        out[tag + "_gain"] = sum(b.get(k) == target.get(k) for k in keys)
        out[tag + "_loss"] = sum(a.get(k) == target.get(k) for k in keys)
    return out


def assess(items, sig, ref):
    pred, old, m, t, c, r = items
    if not (
        pred["design"] == ref["design_id"]
        and pred["input"]
        == m["input"]["plans"]
        == r["input"]["plans"]
        == t["input"][0]
        == sig["plans"]
        and m["input"]["topology"] == c["input"]["topology"] == sig["topology"]
        and m["input"]["redraw_drafts"] == sig["redraw_drafts"]
        and m["input"]["cross_generator"] == sig["cross_generator"]
    ):
        raise ValueError("Mismatched plan")
    target = reference(ref["geometry_text"])
    truth = slots(target)
    out = evaluate(pred, old, m, t, target)

    def read(v):
        tokens = v["plan"].get("actions")
        return slots(trace(tokens), v["selected"]) if tokens else {}

    baseline = read(pred["pred"]["joint"])
    for k, v in pred["pred"].items():
        z = out["scores"][k]
        z.update({key: v[key] for key in VOTES})
        z.update(changes(baseline, read(v), truth))
    info = {}
    for k in ("geometry", "program"):
        tokens = r["records"][k].get("actions")
        stage = blockage(trace(tokens) if tokens else None, target)
        d = c["scores"][k]
        if (stage != "feasible" and d["complete"]) or (stage == "rejected") != (
            m[k]["reason"] == "rejected"
        ):
            raise ValueError("Complete assignment violates incidence")
        info[k] = {
            "reason": m[k]["reason"],
            "stage": stage,
            **{
                q: d[q] for q in ("complete", "verified", "joint", "exact", "incidence")
            },
        }
    return {**out, "diagnostic": info}


def decision(scores):
    z = {(r["support"], r["method"]): r for r in scores}
    a = z["all", "local"]
    b = z["all", "joint"]
    flags = {
        "incidence": int(
            a["incidence"] > max(b["incidence"], z["all", "shift"]["incidence"])
        ),
        "novel": int(
            z["novel", "local"]["incidence"] >= z["novel", "joint"]["incidence"]
        ),
        "order": int(a["oriented"] >= b["oriented"]),
        "exact": int(a["exact"] >= b["exact"]),
    }
    return {**flags, "draw": int(all(flags.values()))}


def diagnose(rows):
    out = []
    for k, n in (("geometry", 141), ("program", 126)):
        data = [r["diagnostic"][k] for r in rows]
        if sum(x["complete"] for x in data) != n:
            raise ValueError("Original coverage drift")
        for axis in ("reason", "stage"):
            for name in sorted({x[axis] for x in data}):
                d = [x for x in data if x[axis] == name]
                out.append(
                    {
                        "arm": k,
                        "axis": axis,
                        "reason": name,
                        "n": len(d),
                        "incomplete": sum(1 - x["complete"] for x in d),
                        **{
                            m: sum(x[m] for x in d)
                            for m in (
                                "incidence",
                                "exact",
                                "complete",
                                "verified",
                                "joint",
                            )
                        },
                    }
                )
    return out


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Lost design")
    scores = []
    for tag, n in REGIONS.items():
        subset = [r for r in rows if tag in r["tags"]]
        if len(subset) != n:
            raise ValueError("Stratum changed")
        for k in ARMS:
            v = [r["scores"][k] for r in subset]
            keys = (
                *METRICS,
                *VOTES,
                "panel_changed",
                "panel_gain",
                "panel_loss",
                "link_changed",
                "link_gain",
                "link_loss",
            )
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{m: sum(t[m] for t in v) for m in keys},
                }
            )
    keys = [(k, m) for k in ARMS[1:] for m in ("incidence", "oriented", "exact")]
    d = np.array(
        [[r["scores"][k][m] - r["scores"]["joint"][m] for k, m in keys] for r in rows],
        float,
    )
    pairs = []
    groups = cluster([r["group"] for r in rows], d)
    for (k, m), x, (avg, lo, hi), c in zip(keys, d.T, interval(d), groups, strict=True):
        if c["groups"] != 325 or c["delta_ppm"] != avg:
            raise ValueError("Group drift")
        pairs.append(
            {
                "method": k,
                "metric": m,
                "gain": int(sum(x > 0)),
                "loss": int(sum(x < 0)),
                "ppm": int(avg),
                "lo": int(lo),
                "hi": int(hi),
                "group_lo": c["lo_ppm"],
                "group_hi": c["hi_ppm"],
            }
        )
    return {
        "local_draft_scores.csv": scores,
        "local_draft_pairs.csv": pairs,
        "local_draft_gate.csv": [decision(scores)],
        "local_draft_failures.csv": diagnose(rows),
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    a = src["local_draft_guidance"][0]
    if not (
        a["plan"] == digest(PLAN)
        and a["plans"] == h["plans"] == PLANS
        and a["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and h["cross_generator"] == CROSS
        and src["seam_multiplicity"][0]["sources"]
        == {k: h[k] for k in ("cross_generator", "plans", "redraw_drafts", "topology")}
        and h["seam_multiplicity"]
        == "aa8cf1c6ad1db89d10cd4d5e0d110459d3ffa97a3969142f22136bd9ca556f65"
    ):
        raise ValueError("Wrong protocol")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": a["plan"],
        "helpers": {
            **src["seam_multiplicity"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "cluster_plan_rules",
                    "score_anonymous_beam",
                    "score_prefix_beam",
                    "summarize_visual_mates",
                    "grade_presence_mass",
                )
            ),
        },
    }
    out = root / "local_draft_grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed totals")
        print("Verified local draft guidance")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        data = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": sig, **assess(data, sig, truth[i - 1])})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
