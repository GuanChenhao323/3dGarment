"""Stress the original 8B results by changing only panel sampling origins."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_cyclic_reindex import reindex
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_paired_strict import t2
from grade_program_peers import study
from paired_controls import references
from paired_endpoint import DEVELOPMENT, locked
from paired_program_peers import DRAW, archive
from predict_stitch_program import digest
from project_stitch_addresses import answers
from rematch_coupled_images import changes
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from trace_paired_policy_disagreement import LOOK

from sewable.eval.metrics import match_panels
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

PLAN = Path("docs/paired-sampling.md")
METHODS = ("raw", "procedure", "emitted")
MODES = ("original", "next", "anchor")
MEASURES = ("complete", "t2", "strict", "verified")
BASE = {"raw": (80, 64, 59), "procedure": (109, 81, 76), "emitted": (108, 78, 76)}


def transfer(p, truth, target_anchor):
    gt, graph = truth
    maps = {}
    seen = {}
    for mode in MODES:
        left = p if mode == "original" else reindex(p, mode == "anchor")
        right = target_anchor if mode == "anchor" else gt
        m = match_panels(left, right)
        key = tuple((u, v) for u, v, _ in m["pairs"])
        if key not in seen:
            g, info = intent_transfer(p, gt, graph, matching=m)
            if info["n_declared"] or len(matched_ops(g)) != info["n_gt_match"]:
                raise ValueError("Non-independent transfer")
            seen[key] = (g, info["per_stitch"])
        maps[mode] = (key, *seen[key])
    return maps


def projected(p, item, method):
    r = item["variants"][method]
    if "owner" in r:
        r = item["variants"][r["owner"]]
    if (
        r["status"] != "ok"
        or set(r["vertices"]) != set(p.panels)
        or r["motion"] > 10.00001
    ):
        raise ValueError("Changed projection")
    q = p.copy()
    for k, panel in q.panels.items():
        panel.vertices[:] = r["vertices"][k]
        if np.abs(panel.vertices - p.panels[k].vertices).sum(1).max() > 10.00001:
            raise ValueError("Out of budget")
        panel.sync_edges()
    return q


def evaluate(p, q, truth, anchor, initial):
    memo = {}
    hits = {}
    post = None
    for mode, (order, g, links) in initial.items():
        ops = matched_ops(g)
        key = compact(ops)
        if key not in memo:
            memo[key] = t2(q, g)[:2]
        passed, cut = memo[key]
        complete = int(len(ops) == len(q.stitches) == len(truth[0].stitches) > 0)
        strict = complete * passed
        verified = 0
        if strict and not cut and all(residual(q, x) <= 3 for x in ops):
            if post is None:
                post = initial if q is p else transfer(q, truth, anchor)
            _, fresh, now = post[mode]
            verified = int(
                changes(links, now)["same_match"] == len(ops)
                and all(residual(q, x) <= 3 for x in matched_ops(fresh))
            )
        hits[mode] = {
            "rejected": 0,
            "changed": int(order != initial["original"][0]),
            "different": int(links != initial["original"][2]),
            "matched": len(ops),
            "complete": complete,
            "t2": passed,
            "strict": strict,
            "verified": verified,
        }
    return hits


def one(task):
    i, draw, lookup, df, lf, ref, texts, raw = task
    name = f"case_{i:03d}.json"
    d = checked(draw, {name: df}, i)
    g = checked(lookup, {name: lf}, i)
    if g["input"] != df or d["design"] != ref["design_id"]:
        raise ValueError("Different design")
    target = reference(ref)
    anchor = reindex(target[0], True)
    scores = {}
    evidence = {}
    for arm, methods in (("geometry", ("raw", "procedure")), ("program", ("emitted",))):
        item = d["drawings"][arm]
        if "invalid" in item:
            for k in methods:
                if not g["results"][arm + "_" + methods[-1]]["generation_rejected"] or (
                    k == "raw" and raw["status"] != "generation_rejected"
                ):
                    raise ValueError("Rejection drift")
                scores[k] = {
                    m: {
                        **dict.fromkeys(
                            (*MEASURES, "matched", "changed", "different"), 0
                        ),
                        "rejected": 1,
                    }
                    for m in MODES
                }
            continue
        p = parse_output(texts[arm], arm)[0]
        initial = transfer(p, target, anchor)
        if compact(initial["original"][2]) != compact(g["proof"][arm]["initial"]):
            raise ValueError("Changed original matches")
        evidence[arm] = {
            m: {"pairs": order, "links": links}
            for m, (order, _, links) in initial.items()
        }
        for k in methods:
            q = p if k == "raw" else projected(p, item, k)
            results = evaluate(p, q, target, anchor, initial)
            old = raw if k == "raw" else g["results"][arm + "_" + k]
            if any(
                results["original"][field] != int(old[field])
                for field in (*MEASURES, "matched")
                if field != "verified" or k != "raw"
            ):
                raise ValueError("Different original outcome")
            scores[k] = results
    return {"input": [df, lf], "scores": scores, "evidence": evidence}


def effect(x):
    x = np.asarray(x, int)
    rng = np.random.default_rng(0)
    means = x[rng.integers(len(x), size=(2000, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "gain": int(sum(x > 0)),
        "loss": int(sum(x < 0)),
        "delta_ppm": round(1e6 * x.mean()),
        "lo_ppm": round(1e6 * lo),
        "hi_ppm": round(1e6 * hi),
    }


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Missing designs")
    totals = []
    pairs = []
    stability = []
    for mode in MODES:
        for k in METHODS:
            records = [r["scores"][k][mode] for r in rows]
            v = {m: sum(r[m] for r in records) for m in records[0]}
            if (
                mode == "original"
                and tuple(v[m] for m in ("t2", "strict", "verified")) != BASE[k]
            ):
                raise ValueError("Historical replay drift")
            totals.append({"mode": mode, "method": k, "n": len(rows), **v})
            if mode != "original":
                for metric in MEASURES:
                    values = [
                        r["scores"][k][mode][metric]
                        - r["scores"][k]["original"][metric]
                        for r in rows
                    ]
                    stability.append(
                        {"mode": mode, "method": k, "metric": metric, **effect(values)}
                    )
        for k in ("raw", "procedure"):
            for metric in MEASURES:
                values = [
                    r["scores"]["emitted"][mode][metric] - r["scores"][k][mode][metric]
                    for r in rows
                ]
                pairs.append(
                    {"mode": mode, "control": k, "metric": metric, **effect(values)}
                )
    return {
        "sampling_scores.csv": totals,
        "sampling_pairs.csv": pairs,
        "sampling_changes.csv": stability,
    }


def run(val, refs, draw, lookup, root, first, published):
    cases, _, df, lf = study(val, refs, draw, lookup)
    _, texts, _ = answers(val.parent / "paired", val, False)
    sealed = locked(val / "graded.json", DEVELOPMENT)
    path = val / "grade/scores.csv"
    if digest(path) != sealed["scores"]:
        raise ValueError("Geometry grade changed")
    with path.open() as f:
        raw = {
            int(r["rank"]): r
            for r in csv.DictReader(f)
            if r["arm"] == "geometry" and r["method"] == "raw"
        }
    if len(raw) != 500:
        raise ValueError("Missing raw comparison")
    out = root / "program_sampling"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "helpers": signature(
            (
                "paired_program_peers",
                "grade_program_peers",
                "grade_paired_strict",
                "trace_paired_policy_disagreement",
                "audit_cyclic_reindex",
                "rematch_coupled_images",
                "project_stitch_addresses",
                "score_stitch_program",
                "paired_controls",
                "solve_local_seam_graph",
            )
        ),
        "draw": DRAW,
        "lookup": LOOK,
        "inputs": DEVELOPMENT,
        "refs": digest(refs),
        "metrics": [
            digest(Path("sewable/eval") / name)
            for name in ("metrics.py", "sewability.py")
        ],
    }
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        for r in rows:
            name = f"case_{r['rank']:03d}.json"
            if r["input"] != [df[name], lf[name]]:
                raise ValueError("Unpaired rows")
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Changed summary")
        print("Verified development sampling sensitivity")
        return
    cases = cases[:8] if first else cases
    targets = references(cases, "val", refs)
    tasks = []
    for c in cases:
        i = c["rank"]
        name = f"case_{i:03d}.json"
        tasks.append(
            (
                i,
                draw,
                lookup,
                df[name],
                lf[name],
                targets[c["garment_id"]],
                {k: v[i - 1] for k, v in texts.items()},
                raw[i],
            )
        )
    with ProcessPoolExecutor(max_workers=2) as pool:
        stream = pool.map(one, tasks)

        def evaluate_row(i, name):
            row = next(stream)
            if row["input"] != [df[name], lf[name]] or i != int(name[5:8]):
                raise ValueError("Changed result order")
            return row

        results = archive(out, stamp, first, evaluate_row, tables)
    if not first:
        print(render(tables(results)["sampling_scores.csv"]).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
