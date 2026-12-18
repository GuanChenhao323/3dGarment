"""Check gated changes against reference graphs and bound all two-parent block combinations."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_slot_incidence import graph, isomorphic
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_silent_caption import STRATA
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_caption_blocks import EDITS, SPEC, blocks, sparse, study
from plan_conditional_links import PILOT, private
from port_exchanges import exchange, legal_actions
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

PRED = "8d1ff839b713b269a7d11d08ef69363ae9f17dea077a2815b98d54da510478c3"
GRADE = "a573520604106a3c6361e5b9b5591b5f320e5ff3809e4ba1056d1a90f1117469"
CONTROLS = ("joint", "caption", "transfer")
LIMIT = 4096


def reach(j, c, target):
    parts = blocks(j, c, j)
    change = [b["keys"] for b in parts if b["structural"]]
    same = [b["keys"] for b in parts if not b["structural"]]
    status = {
        "attempts": 0,
        "structural": len(change),
        "neutral": len(same),
        "found": 0,
        "unresolved": 0,
    }
    if len(change) > 12:
        return {**status, "unresolved": 1}
    goal = graph(target)

    def select(sets, mask):
        return [k for i, g in enumerate(sets) if mask >> i & 1 for k in g]

    for i in range(1 << len(change)):
        base = select(change, i)
        for m in range(1 << len(same)):
            if status["attempts"] >= LIMIT:
                return {**status, "unresolved": 1}
            status["attempts"] += 1
            keys = base + select(same, m)
            seq = legal_actions(exchange(j, c, keys))
            if seq is None:
                continue
            if isomorphic(graph(shape(seq)), goal):
                return {**status, "found": 1, "mask": [i, m], "actions": seq}
            # The remaining neutral subsets have exactly this named multigraph.
            break
    return status


def evaluate(src, pred, old, ref, vocab):
    target = structure(json.loads(ref["geometry_text"]))
    plans = src["plans"]
    scores = {}
    for k in (*CONTROLS, *EDITS):
        v = plans[k] if k in CONTROLS else pred["plans"][k]
        z = tally(v, target, plans["joint"]["actions"])
        scores[k] = {m: z[m] for m in METRICS}
        if k in CONTROLS and any(z[m] != old["scores"][k][m] for m in METRICS):
            raise ValueError("Changed parents")
        if k in EDITS:
            if not old["available"] and z["changed"]:
                raise ValueError("Edit without caption")
            scores[k].update(
                changed=z["changed"],
                fallback=v["fallback"],
                accepted=v["accepted"],
                candidates=v["candidates"],
            )
    j, c, g = (bool(scores[k]["incidence"]) for k in ("joint", "caption", "graph"))
    proof = None
    if not (j or c):
        proof = reach(
            sparse(vocab, plans["joint"]), sparse(vocab, plans["caption"]), target
        )
        if any(scores[k]["incidence"] for k in ("graph", "fine")) and not (
            proof["found"] or proof["unresolved"]
        ):
            raise ValueError("Unreachable selection")
    counts = {
        "both": int(j and c),
        "joint_only": int(j and not c),
        "caption_only": int(c and not j),
        "lost_shared": int(j and c and not g),
        "protected": int(j and not c and g),
        "adopted": int(c and not j and g),
        "created": int(g and not (c or j)),
        "extra": proof["found"] if proof else 0,
        "unknown": proof["unresolved"] if proof else 0,
    }
    return dict(
        scores=scores,
        counts=counts,
        proof=proof,
        **{k: old[k] for k in ("tag", "group", "available")},
    )


def decision(t, parts):
    def delta(tag, k, metric="incidence"):
        return t[tag, "graph"][metric] - t[tag, k][metric]

    v = {k: delta("all", k) for k in (*CONTROLS, "wrong")}
    v.update(
        exact=delta("all", "joint", "exact"),
        boundary=delta("boundary", "joint"),
        novel=delta("novel", "joint"),
    )
    gate = (
        min(v["joint"], v["caption"]) >= 5
        and min(v["transfer"], v["wrong"]) > 0
        and min(v["exact"], v["boundary"], v["novel"]) >= 0
    )
    return dict(
        **v, draw=int(gate), stop_selection=int(parts["extra"] + parts["unknown"] < 5)
    )


def tables(rows):
    scores = {}
    pairs = []
    flow = []
    for tag, n in STRATA.items():
        subset = [r for r in rows if tag == "all" or r["tag"] == tag]
        if len(subset) != n:
            raise ValueError("Denominator changed")
        for text in (False, True):
            g = [r for r in subset if not text or r["available"]]
            name = tag + ("_text" if text else "")
            desc = {"support": name, "n": len(g)}
            for k in (*CONTROLS, *EDITS):
                v = [r["scores"][k] for r in g]
                scores[name, k] = {
                    **desc,
                    "method": k,
                    **{m: sum(q[m] for q in v) for m in METRICS},
                }
            for k in EDITS:
                scores[name, k].update(
                    {
                        m: sum(r["scores"][k][m] for r in g)
                        for m in ("changed", "fallback", "accepted", "candidates")
                    }
                )
            x = {m: sum(r["counts"][m] for r in g) for m in g[0]["counts"]}
            if (
                scores[name, "graph"]["incidence"]
                != x["both"]
                - x["lost_shared"]
                + x["protected"]
                + x["adopted"]
                + x["created"]
            ):
                raise ValueError("Nonconserving transition")
            flow.append({**desc, **x})
            cols = [
                (k, m)
                for k in (*CONTROLS, "wrong", "fine")
                for m in ("incidence", "exact")
            ]
            d = np.array(
                [
                    [r["scores"]["graph"][m] - r["scores"][k][m] for k, m in cols]
                    for r in g
                ]
            )
            for (k, m), v, (avg, l, h), c in zip(
                cols, d.T, interval(d), cluster([r["group"] for r in g], d), strict=True
            ):
                if avg != c["delta_ppm"]:
                    raise ValueError("Wrong estimator")
                pairs.append(
                    dict(
                        **desc,
                        control=k,
                        metric=m,
                        gain=int(sum(v > 0)),
                        loss=int(sum(v < 0)),
                        delta_ppm=int(avg),
                        lo_ppm=int(l),
                        hi_ppm=int(h),
                        groups=c["groups"],
                        graph_lo=c["lo_ppm"],
                        graph_hi=c["hi_ppm"],
                    )
                )
    details = [
        {k: r.pop(k) for k in ("changed", "fallback", "accepted", "candidates")}
        | {k: r[k] for k in ("support", "method", "n")}
        for r in scores.values()
        if r["method"] in EDITS
    ]
    return {
        "blocks_scores.csv": list(scores.values()),
        "blocks_changes.csv": pairs,
        "blocks_flow.csv": flow,
        "blocks_edits.csv": details,
        "blocks_decision.csv": [decision(scores, flow[0])],
    }


def run(root, paired, refs, first, published):
    private(root)
    p, m, f, vocab = study(root)
    q = root / "caption_blocks"
    b = root / "silent_grade"
    out = root / "caption_blocks_grade"
    a, g = inputs(q, "all", "plan_caption_blocks")
    c, h = inputs(b, "all", "grade_silent_caption")
    if not (
        digest(q / "all/done.json") == PRED
        and digest(b / "all/done.json") == GRADE
        and a["base"] == c["plans"]
        and a["spec"] == digest(SPEC)
        and m["paired"] == digest(paired / "paired.json")
        and c["refs"] == digest(refs)
    ):
        raise ValueError("Bad inputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **c["helpers"],
            **signature(
                (
                    "check_slot_incidence",
                    "plan_caption_blocks",
                    "grade_silent_caption",
                    "score_anonymous_beam",
                )
            ),
        },
        "plans": PRED,
        "control": GRADE,
        "refs": digest(refs),
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Changed study")
    rows = []
    truth = cohort(paired, refs)
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src, pred, old = checked(p, f, i), checked(q, g, i), checked(b, h, i)
        if not pred["input"] == f[name] == old["input"][0]:
            raise ValueError("Mismatched case")
        r = dict(
            rank=i,
            input=[f[name], g[name], h[name]],
            **evaluate(src, pred, old, truth[i - 1], vocab),
        )
        if published and checked(out, idx, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed evidence")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed publication")
    else:
        seal(out, meta, rows, first, t)
    for k in t:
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
