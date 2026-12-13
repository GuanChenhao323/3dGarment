"""Paired tests of redistributing the same target side lengths on a fixed drawing."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from paired_runs import reduce_runs
from predict_stitch_program import digest, record_json
from project_run_pool import ARMS
from score_coupled_images import displacement
from score_joint_runs import exact
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import decoded
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact


def check_targets(p, groups, first, second):
    def shares(ops):
        values = {}
        for op in ops:
            x, y = pair(*op[1:3])
            total = p.edge(x).length() + p.edge(y).length()
            frac = 0.5 if op[0] == "seam_equal" else op[3] / (1 + op[3])
            values[x, y] = (total, frac if x == tuple(op[1]) else 1 - frac)
        return values

    old, new = map(shares, (first, second))
    if (
        len(first) != len(second)
        or old.keys() != new.keys()
        or set(old) != {k for group in groups for k in group}
    ):
        raise ValueError("Wrong keys")
    for group in groups:
        a, b = (math.fsum(t[k][0] * t[k][1] for k in group) for t in (old, new))
        parts = [new[k][1] for k in group]
        if (
            not math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10)
            or max(parts) - min(parts) > 1e-10
        ):
            raise ValueError("Material budget or fraction mismatch")


def measure(q, trace, proof, eligible):
    ops = {pair(*r[1:3]): r for r in trace["ops"]}
    bad = {k for k, t in ops.items() if residual(q, t) > 3}
    goals = []
    for g in proof:
        mapped = [pair(*t) for t in g["mapped"]]
        goals.append(
            int(len(g["keys"]) == len(mapped) and not bad.intersection(mapped))
        )
    solved = sum(goals)
    if eligible and len(goals) != 2:
        raise ValueError("Different critical groups")
    return {
        "over": len(bad),
        "solved": solved,
        "all_solved": int(bool(eligible) and solved == 2),
        "directed": int(not bad),
    }, goals


def evaluate(v, b, z, t, u):
    d = v["drafts"]["free"]["drawing"]
    outcomes = {}
    proof = {}
    if d["status"] == "ok":
        p = parse_output(compact(d["geometry"]), "geometry")[0]
        groups = reduce_runs(decoded(p))[1]
        trace = b["proof"]["free"]["initial"]
    else:
        p = None
    for m in ARMS:
        base = t["values"][m]
        evidence = [r for r in t["proof"] if r["method"] == m]
        info = {
            "eligible": base["eligible"],
            "critical": base["critical"],
            "matched": base["matched"],
            "changed": int(u["changes"][m] > 0),
            "blocks": u["changes"][m],
        }
        a = z["entries"][z["owners"][m]]
        c = u["entries"][u["owners"][m]] if u["changes"][m] else a
        if p is not None:
            check_targets(p, groups, a["ops"], c["ops"])
        for suffix, e in (("", a), ("_pool", c)):
            name = m + suffix
            if p is None:
                scores = {"over": 0, "solved": 0, "all_solved": 0, "directed": 0}
                bits = []
                delta = 0.0
            else:
                if e["solution"]["status"] != "ok":
                    raise ValueError("Projection missing")
                q = restore(p, **e["solution"]["step"])
                delta = displacement(p, q)
                if delta > 10.00001:
                    raise ValueError("Motion exceeded")
                scores, bits = measure(q, trace, evidence, base["eligible"])
                scores["directed"] *= b["scores"]["free_eq"]["complete"]
            if not suffix and any(
                scores[k] != base[k] for k in ("solved", "all_solved")
            ):
                raise ValueError("Different local transfer")
            outcomes[name] = {
                **info,
                **scores,
                "rejected": int(p is None),
                "peak_um": round(delta * 1e3),
            }
            proof[name] = bits
    return outcomes, proof


def report(rows, first):
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in ARMS:
            a = [r["scores"][m] for r in group]
            b = [r["scores"][m + "_pool"] for r in group]
            metrics = {
                k: sum(x[k] for x in a)
                for k in (
                    "eligible",
                    "critical",
                    "matched",
                    "changed",
                    "blocks",
                    "rejected",
                )
            }
            for prefix, data in (("local_", a), ("pool_", b)):
                metrics[prefix + "peak_um"] = max(x["peak_um"] for x in data)
                for k in ("over", "solved", "all_solved", "directed"):
                    metrics[prefix + k] = sum(x[k] for x in data)
            for k in ("all_solved", "directed"):
                delta = [x[k] - y[k] for x, y in zip(a, b, strict=True)]
                metrics["gain_" + k] = delta.count(1)
                metrics["loss_" + k] = delta.count(-1)
                metrics["p_" + k + "_ppm"] = round(
                    1e6 * exact(delta.count(1), delta.count(-1))
                )
            change = [
                x["all_solved"] - y["all_solved"]
                for x, y in zip(a, b, strict=True)
                if x["eligible"]
            ]
            if change:
                mean, lo, hi = interval(np.array(change)[:, None])[0]
                metrics.update(delta_ppm=int(mean), lo_ppm=int(lo), hi_ppm=int(hi))
            else:
                metrics.update(delta_ppm=0, lo_ppm=0, hi_ppm=0)
            table.append({"support": tag, "method": m, "n": len(group), **metrics})
    return {"pool.csv": table}


def run(vec, base, project, transfer, uniform, out, first):
    roots = [vec, base, project, transfer, uniform]
    names = (
        "draw_panel_vectors",
        "grade_panel_vectors",
        "project_common_start",
        "check_run_transfer",
        "project_run_pool",
    )
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    links = [digest(p / "all/done.json") for p in roots]
    _, pilot = inputs(uniform, "first", names[-1])
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["inputs"][1:] != links[:3]
        or meta[4]["inputs"] != links[0:3:2]
        or len(pilot) != 8
        or any(h[4][k] != v for k, v in pilot.items())
    ):
        raise ValueError("Invalid source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[3]["helpers"],
                **meta[4]["helpers"],
                **signature((*names, "score_joint_runs", "summarize_visual_mates")),
            },
            "inputs": links,
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        v, b, z, t, u = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        hashes = [hh[f] for hh in h]
        if t["input"][1:] != hashes[:3] or u["input"] != hashes[0:3:2]:
            raise ValueError("Mixed sources")
        values, proof = evaluate(v, b, z, t, u)
        row = {
            "rank": i,
            "source": stamp,
            "input": hashes,
            "scores": values,
            **{k: t[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, json.loads(compact({**row, "proof": proof})))
        rows.append(row)
        files[f] = digest(out / f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("vec", "base", "project", "transfer", "uniform", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
