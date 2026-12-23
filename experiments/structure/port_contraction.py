"""Shorten feasible panel edits without changing proposed sewing relationships."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linprog
from shared_lengths import TARGET, slopes
from solve_local_seam_graph import residual

from experiments.structure import port_drift as source
from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

base = source.base
draw = source.draw
STUDY = source.policy.STUDY + "_contract"
SPEC = Path("docs/port-contraction.md")
METHODS = ("shared", "local")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": source.protocol(features, paired),
    }


def factors(names, weights, lines, shared):
    col = {k: 0 if shared else i for i, k in enumerate(names)}
    n = 1 if shared else len(names)
    mat = []
    rhs = []
    for a, b, x, y, dx, dy, low, high, limit in lines:
        for u, v in ((low, -1.0), (-high, 1.0)):
            r = np.zeros(n)
            r[col[a]] += u * dx
            r[col[b]] += v * dy
            mat.append(r)
            rhs.append(limit - u * x - v * y)
    cost = [sum(weights)] if shared else weights
    result = linprog(cost, A_ub=mat, b_ub=rhs, bounds=(0, 1), method="highs-ds")
    if not result.success:
        return None
    return {k: float(np.clip(result.x[j], 0, 1)) for k, j in col.items()}


def apply(step, alpha):
    s = step["solution"]
    panels = {}
    for k, d in s["panels"].items():
        panels[k] = {
            "shift": (np.asarray(d["shift"]) * alpha[k]).tolist(),
            "length": [None if x is None else x * alpha[k] for x in d["length"]],
        }
    return {"factor": step["factor"], "solution": {**s, "panels": panels}}


def contract(p, ops, step, shared):
    if not step["factor"]:
        return {"status": "fixed"}
    sol = step["solution"]
    if not 0 <= sol["radius"] <= 10.00001:
        raise ValueError("Budget drift")
    q = restore(p, **step)
    names = sorted(p.panels)
    weights = [
        float(abs(np.asarray(sol["panels"][k]["shift"])).sum()) * step["factor"]
        for k in names
    ]
    lines = []
    for op in ops:
        a, b = map(tuple, op[1:3])
        if any(sol["panels"][k]["length"][i] is None for k, i in (a, b)):
            raise ValueError("Rotating stitch")
        x, y = p.edge(a).length(), p.edge(b).length()
        dx, dy = q.edge(a).length() - x, q.edge(b).length() - y
        after = residual(q, op)
        if after > 3:
            raise ValueError("Not Complete")
        lines.append((a[0], b[0], x, y, dx, dy, *slopes(op), max(TARGET, after)))
    alpha = factors(names, weights, lines, shared)
    if alpha is None:
        return {"status": "fallback_lp"}
    saved = sum(w * (1 - alpha[k]) for k, w in zip(names, weights, strict=True))
    if saved <= 1e-7:
        return {"status": "fixed"}
    short = apply(step, alpha)
    try:
        out = restore(p, **short)
    except ValueError:
        return {"status": "fallback_shape"}
    if any(not residual(out, op) <= 3 for op in ops):
        return {"status": "fallback_seam"}
    if _degenerate_edges(out, SolverConfig().min_edge_mm, p) or failures(
        out
    ) - failures(p):
        return {"status": "fallback_cut"}
    return {
        "status": "shorter",
        "alpha": alpha,
        "saved_um": round(saved * 1000),
        "step": short,
    }


def inputs(src, i):
    hashes, entry, plan, codes = draw.inputs(src[:3], i)
    late = checked(*src[3], i)
    prior = checked(*src[4], i)
    key = f"case_{i:03d}.json"
    chain = [*hashes, src[3][1][key]]
    if late["input"] != hashes or prior["input"] != chain:
        raise ValueError("Crossed source")
    sol = entry["solutions"].copy()
    v = late["result"]
    if "owner" not in v:
        sol["program"] = v["program"]
    elif v["owner"] == "equal":
        sol["program"] = sol["equal"]
    elif v["owner"] != "plain" or codes != plan["operations"]:
        raise ValueError("Command drift")
    return (
        [*chain, src[4][1][key]],
        entry["geometry"],
        codes,
        sol,
        prior["choices"]["late"],
    )


def rows(features, root, paired, ids):
    src = source.archives(features, root, paired)
    for i in ids:
        chain, obj, codes, sol, d = inputs(src, i)
        p = source.policy.parse_output(compact(obj), "geometry")[0]
        steps = {}
        for arm in ("program", "equal"):
            keep = d[arm]["take"]["complete"]
            r = codes if arm == "program" else [0] * len(codes)
            if source.policy.choose(p, obj, r, sol[arm]) != d[arm]:
                raise ValueError("Acceptance drift")
            ops = expand(obj, r)
            steps[arm] = {
                m: contract(p, ops, sol[arm]["step"], m == "shared")
                if keep
                else {"status": "declined"}
                for m in METHODS
            }
        yield {"rank": i, "input": chain, "steps": steps}


def run(features, root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first and not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    ids = PILOT if first else range(1, 501)
    files = {}
    totals = Counter()
    for i, r in zip(ids, rows(features, root, paired, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        obj = {**r, "source": digest(out / "protocol.json")}
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Different choice")
        else:
            record_json(f, obj)
        totals.update(
            {
                arm + "_" + m + "_" + v["status"]: 1
                for arm, d in r["steps"].items()
                for m, v in d.items()
            }
        )
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(dict(totals), flush=True)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
