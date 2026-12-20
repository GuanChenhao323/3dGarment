"""Keep 8B predictions fixed and compare two ways to assign panels during grading."""

import argparse
import json
from pathlib import Path

import numpy as np
from agreed_rematching import optimum
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from ordered_correspondence import EPS, PARENT, minima
from ordered_drawings import MAPPED, E, G, P
from paired8_transfer import load_sources, reconstruct
from paired_program_peers import archive
from predict_stitch_program import digest
from rematch_coupled_images import changes
from score_rule_recovery import expected, score
from score_stitch_program import checked as check_seams
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import structure

from sewable.eval.metrics import UNMATCHED_COST, _geoms, chamfer_2d
from sewable.eval.sewability import intent_transfer, t2_from_report

PLAN = Path("docs/ordered-sensitivity.md")
KEYS = (E, P, G)


def blank(data):
    return rings(annotated(data, ops=[0] * len(data[1])), False)


def assignments(p, gt, parts, target):
    a, b = (_geoms(v, 2.0, "centroid") for v in (p, gt))
    cost = np.array([[chamfer_2d(i.samples, j.samples) for j in b] for i in a])
    cost = np.where(np.isfinite(cost), cost, UNMATCHED_COST)
    pm = {a[i].name: b[j].name for i, j in optimum(cost)[1]}
    src = {v.name: i for i, v in enumerate(a)}
    dst = {v.name: i for i, v in enumerate(b)}
    geom = {"cost": cost, "panels": pm, "source": src, "target": dst}
    gap, alt = minima(parts, target, geom)[0]

    def pairs(m):
        return {"pairs": [(x, m[x], float(cost[src[x], dst[m[x]]])) for x in pm]}

    return pairs(pm), pairs(alt), int(pm != alt), gap


def outcome(q, gt, labels, stitches, ops, initial, final):
    m, info = initial
    y, post = final
    oracle = matched_ops(m)
    end = matched_ops(y)
    hits = score(labels, stitches, ops, info["per_stitch"])["all"]
    stable = changes(info["per_stitch"], post["per_stitch"])["same_match"] == len(ops)
    report, _, seen = check_seams(q, m)
    valid = bool(oracle) and len(seen) == len(ops) and t2_from_report(report)
    cut = report["summary"]["T1"]["status"] == "fail"
    if len(oracle) != hits["match"] or info["n_declared"] or post["n_declared"]:
        raise ValueError("Independent transfer changed")
    verified = int(
        hits["complete"]
        and stable
        and valid
        and not cut
        and len(end) == len(gt.stitches)
        and all(residual(q, x) <= 3 for x in oracle + end)
    )
    joint = int(
        verified and hits["full_rule"] and all(residual(q, x) <= 3 for x in ops)
    )
    return {
        "complete": hits["complete"],
        "full_rule": hits["full_rule"],
        "verified": verified,
        "joint": joint,
    }


def assess(i, d, g, texts, ref, prev):
    results = {}
    gt, graph = reference(ref)
    labels = expected(gt, graph)
    target = blank(structure(json.loads(ref["geometry_text"])))
    cache = {}
    for key in KEYS:
        arm, policy = key.split("_")
        r = prev["results"][key]
        old = {k: r[k] for k in MAPPED}
        if not r["exact_order"]:
            results[key] = {"eligible": 0, "old": old, "new": old}
            continue
        if arm not in cache:
            text = texts[arm][i - 1]
            p = parse_output(text, arm)[0]
            data = structure(json.loads(text))
            parts = blank(data)
            pre = assignments(p, gt, parts, target)
            start = [intent_transfer(p, gt, graph, matching=m) for m in pre[:2]]
            if (
                json.loads(json.dumps(start[0][1]["per_stitch"]))
                != g["proof"][arm]["initial"]
            ):
                raise ValueError("Initial map changed")
            cache[arm] = p, data, parts, pre, start
        p, data, parts, pre, start = cache[arm]
        q, ops = reconstruct(p, d["drawings"][arm]["variants"], policy)
        post = assignments(q, gt, parts, target)
        end = [intent_transfer(q, gt, graph, matching=m) for m in post[:2]]
        if outcome(q, gt, labels, data[1], ops, start[0], end[0]) != old:
            raise ValueError(f"Unrestricted replay drift {i} {key}")
        new = (
            outcome(q, gt, labels, data[1], ops, start[1], end[1])
            if pre[2] or post[2]
            else old
        )
        results[key] = {
            "eligible": 1,
            "pre": pre[2],
            "post": post[2],
            "initial_gap": pre[3],
            "final_gap": post[3],
            "old": old,
            "new": new,
        }
    return results


def tables(rows):
    counts = []
    effects = []
    w = (
        np.random.default_rng(1212)
        .multinomial(500, np.full(500, 1 / 500), size=10000)
        .astype(float)
    )

    def col(key, version, k):
        return np.array([r["results"][key][version][k] for r in rows])

    for key in KEYS:
        seq = [r["results"][key] for r in rows]
        for k in MAPPED:
            a = col(key, "old", k)
            b = col(key, "new", k)
            counts.append(
                {
                    "method": key,
                    "metric": k,
                    "n": len(seq),
                    "eligible": sum(v["eligible"] for v in seq),
                    **{f: sum(v.get(f, 0) for v in seq) for f in ("pre", "post")},
                    **{
                        f: sum(v.get(f, 0) > EPS for v in seq)
                        for f in ("initial_gap", "final_gap")
                    },
                    "original": int(a.sum()),
                    "adjusted": int(b.sum()),
                    "gained": int(sum(b > a)),
                    "lost": int(sum(b < a)),
                }
            )
            if key == E:
                continue
            x = col(E, "old", k) - a
            y = col(E, "new", k) - b
            for what, v in (("original", x), ("adjusted", y), ("change", y - x)):
                lo, hi = np.percentile(w @ v, [2.5, 97.5])
                effects.append(
                    {
                        "control": key,
                        "metric": k,
                        "contrast": what,
                        "delta": int(v.sum()),
                        "lower": round(float(lo), 3),
                        "upper": round(float(hi), 3),
                    }
                )
    return {"ordered_sensitivity.csv": counts, "ordered_sensitivity_pairs.csv": effects}


def run(val, adr, refs, root, first, published):
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    src = root / "ordered_drawings"
    out = root / "ordered_sensitivity"
    meta, idx = inputs(src, "all", "ordered_drawings")
    if (
        digest(src / "all/done.json") != PARENT
        or meta["drawings"] != hashes
        or meta["refs"] != digest(refs)
    ):
        raise ValueError("Sources changed")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "parent": PARENT,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "agreed_rematching",
                    "ordered_drawings",
                    "ordered_correspondence",
                    "rematch_coupled_images",
                    "solve_local_seam_graph",
                )
            ),
        },
        "modules": [
            digest(Path("sewable/eval") / k) for k in ("metrics.py", "sewability.py")
        ],
    }
    if published:
        rec, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        if rec != stamp or any(
            r["input"] != idx[f"case_{i:03d}.json"] for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive drift")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Table drift")
        print("Reproduced ordered costs")
        return

    def one(i, name):
        prev = checked(src, idx, i)
        results = {}
        d, g, s = source(i)
        if s != prev["input"][0]:
            raise ValueError("Different rank")
        results = assess(i, d, g, texts, truth[i - 1], prev)
        return {"input": idx[name], "results": results}

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    if not first:
        for k in sorted(folder.glob("*.csv")):
            print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
