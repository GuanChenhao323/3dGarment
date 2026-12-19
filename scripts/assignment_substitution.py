"""Minimum reference-panel substitutions for an intended assignment via assignment duality."""

import argparse
from pathlib import Path

import numpy as np
from anonymous_pattern import plan
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_exact_witness import pairs, store_rows
from draw_port_stream import checked
from guard_cut_geometry import failures
from harvest_roundtrip import LOCK
from plan_conditional_links import private
from predict_stitch_program import digest
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix
from score_coupled_images import cohort
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from witness_dimensions import FILES

from sewable.eval.metrics import _geoms, chamfer_2d, match_edges
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/assignment-substitution.md")
ARMS = ("predicted", "declared")
METHODS = ("original", "panel", "joint", "worst", "residual", "two")


def optimum(a):
    i, j = linear_sum_assignment(a)
    return float(a[i, j].sum())


def minimum(c, d, required):
    n = len(c)
    if not (
        c.shape == d.shape == (n, n)
        and np.all(np.isfinite(c))
        and np.all(np.isfinite(d))
    ):
        raise ValueError("Invalid costs")
    i, j = np.where(~np.eye(n, dtype=bool))
    h = c[i, j] - c[i, i]
    f = d[i, j] - d[i, i]
    # v[j]-v[i]+b[i]*(h-f) <= h
    z = np.arange(len(i))
    mat = coo_matrix(
        (
            np.r_[np.ones(len(i)), -np.ones(len(i)), h - f],
            (np.tile(z, 3), np.r_[n + j, n + i, i]),
        ),
        shape=(len(i), 2 * n),
    ).tocsr()
    lo = np.r_[np.zeros(n), np.full(n, -np.inf)]
    hi = np.r_[np.ones(n), np.full(n, np.inf)]
    for k in required:
        lo[k] = 1.0
    lo[n] = hi[n] = 0.0
    cost = np.r_[np.ones(n), np.zeros(n)]
    r = milp(
        cost,
        integrality=cost,
        bounds=Bounds(lo, hi),
        constraints=LinearConstraint(mat, -np.inf, h),
        options={"mip_rel_gap": 0.0},
    )
    if not r.success or abs(r.fun - r.mip_dual_bound) > 1e-6:
        raise ValueError("No certified solution")
    selected = np.flatnonzero(r.x[:n] > 0.5).tolist()
    a = c.copy()
    a[selected] = d[selected]
    if (
        np.trace(a) - optimum(a) > 1e-6
        or abs(len(selected) - r.fun) > 1e-6
        or not set(required).issubset(selected)
    ):
        raise ValueError("Assignment certificate failed")
    return selected


def costs(p, gt, names):
    a = _geoms(p, 2.0, "centroid")
    byname = {v.name: v for v in _geoms(gt, 2.0, "centroid")}
    b = [byname[names[k]] for k in p.panels]

    def table(g):
        return np.array([[chamfer_2d(x.samples, y.samples) for y in b] for x in g])

    return table(a), table(b)


def required_edges(p, gt, names):
    sewn = {tuple(k) for s in p.stitches for k in (s.a, s.b)}
    out = []
    for i, (k, v) in enumerate(p.panels.items()):
        target = gt.panels[names[k]]
        a = match_edges(v, target)
        b = match_edges(target, target)
        ids = [j for panel, j in sewn if panel == k]
        if any(b.get(j) != j for j in ids):
            raise ValueError("Ambiguous target edge")
        if any(a.get(j) != j for j in ids):
            out.append(i)
    return out


def evaluate(p, gt, h, names, truth, orders, baseline):
    keys = list(p.panels)
    c, d = costs(p, gt, names)
    panel = minimum(c, d, [])
    forced = required_edges(p, gt, names)
    joint = minimum(c, d, forced)
    pressure = {k: 0.0 for k in keys}
    for op in orders:
        for k in {op[1][0], op[2][0]}:
            pressure[k] += max(0.0, residual(p, op) - 3.0)
    rank = sorted(range(len(keys)), key=lambda i: -pressure[keys[i]])
    worst = sorted(range(len(keys)), key=lambda i: -c[i, i])
    budget = len(joint)
    if budget < len(panel):
        raise ValueError("Non-nested bound")
    selections = {
        "original": [],
        "panel": panel,
        "joint": joint,
        "worst": worst[:budget],
        "residual": rank[:budget],
        "two": rank[:2],
    }
    if baseline["complete"]:
        selections = {key: [] for key in selections}
    by_choice = {}
    scores = {}
    for k, ids in selections.items():
        key = tuple(sorted(ids))
        if key not in by_choice:
            q = p.copy()
            for i in ids:
                n = keys[i]
                v = gt.panels[names[n]].copy()
                v.name = n
                q.panels[n] = v
            a = c.copy()
            a[ids] = d[ids]
            # Restore the actual independent evaluator order, including tie handling.
            target = list(gt.panels)
            pos = [target.index(names[n]) for n in keys]
            i, j = linear_sum_assignment(a[:, np.argsort(pos)])
            matching = {
                "pairs": [
                    (keys[u], target[v], float(a[u, pos.index(v)]))
                    for u, v in zip(i, j, strict=True)
                ]
            }
            g, info = intent_transfer(q, gt, h, matching=matching)
            ops = matched_ops(g)
            same = sum(names[u] == v for u, v, _ in matching["pairs"])
            cut = int(bool(failures(q)))
            fixed = sum(residual(q, o) > 3.0 for o in truth)
            complete = int(len(ops) == len(truth))
            by_choice[key] = {
                "n_changed": len(ids),
                "named": int(same == len(keys)),
                "matched": len(ops),
                "complete": complete,
                "cut": cut,
                "cut_complete": complete * (1 - cut),
                "over": fixed,
            }
            if info["n_gt_match"] != len(ops):
                raise ValueError("Incomplete transfer")
        scores[k] = by_choice[key]
    if any(
        scores["original"][k] != baseline[j]
        for k, j in (
            ("complete", "complete"),
            ("cut", "cut"),
            ("matched", "matched"),
            ("over", "supplied_over"),
        )
    ):
        raise ValueError("Different baseline")
    return {
        "panel": panel,
        "joint": joint,
        "forced": forced,
        "selections": selections,
        "scores": scores,
    }


def case(items, ref):
    w, a, dim, _ = items
    gt, h = reference(ref)
    seq, _, _ = plan(a["actions"]["direct"])
    names = dict(zip(seq, sorted(gt.panels), strict=True))
    result = {}
    for mode in ARMS:
        obj = w["drawings"][mode]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        truth = expand(obj, w["rules"]["declared"])
        orders = expand(obj, w["rules"][mode])
        result[mode] = evaluate(p, gt, h, names, truth, orders, dim["scores"][mode])
    return result


def tables(rows):
    out = []
    hist = []
    for tag in ("novel", "familiar"):
        for m in ARMS:
            group = [
                r["result"][m]
                for r in rows
                if r["novel"] == (tag == "novel")
                and not r["result"][m]["scores"]["original"]["complete"]
            ]
            for k in METHODS:
                parts = [r["scores"][k] for r in group]
                vals = {j: sum(s[j] for s in parts) for j in parts[0]}
                small = [s for s in parts if s["n_changed"] <= 2]
                out.append(
                    dict(
                        support=tag,
                        drawing=m,
                        choice=k,
                        n=len(group),
                        **vals,
                        small=len(small),
                        small_hit=sum(s["complete"] for s in small),
                        same_hit=sum(
                            r["scores"][k]["complete"]
                            * r["scores"]["joint"]["complete"]
                            for r in group
                        ),
                    )
                )
            for j in ("panel", "forced", "joint"):
                sizes = [len(r[j]) for r in group]
                hist.append(
                    {
                        "support": tag,
                        "drawing": m,
                        "choice": j,
                        "n": len(sizes),
                        "zero": sizes.count(0),
                        "one": sizes.count(1),
                        "two": sizes.count(2),
                        "three_four": sum(3 <= v <= 4 for v in sizes),
                        "five_plus": sum(v >= 5 for v in sizes),
                        "maximum": max(sizes),
                    }
                )
    return {"subpanel_counts.csv": out, "subpanel_sizes.csv": hist}


def run(root, paired, refs, first, published):
    private(root)
    names = {k: FILES[k] for k in ("witness_closure", "exact_witness")}
    names.update(
        witness_dimensions="witness_dimensions", full_incidence="full_incidence"
    )
    src = {k: inputs(root / k, "all", s) for k, s in names.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in names}
    m = src["witness_dimensions"][0]
    if (
        hashes["witness_dimensions"] != LOCK
        or any(m["sources"][k] != hashes[k] for k in names if k != "witness_dimensions")
        or digest(refs) != src["exact_witness"][0]["refs"]
        or digest(paired / "paired.json") != src["exact_witness"][0]["paired"]
        or any(
            digest(Path("sewable") / (k + ".py")) != v for k, v in m["modules"].items()
        )
    ):
        raise ValueError("Wrong sources")
    out = root / "assignment_substitution"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *names.values(),
                    "anonymous_pattern",
                    "harvest_roundtrip",
                    "solve_local_seam_graph",
                )
            ),
        },
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed protocol")
    truth = cohort(paired, refs)
    order = pairs(root, src["full_incidence"][1], truth)
    rows = []
    for j, (u, v) in enumerate(order[:2] if first else order):
        for i in (u, v):
            name = f"case_{i:03d}.json"
            sig = {k: f[name] for k, (_, f) in src.items()}
            items = [checked(root / k, f, i) for k, (_, f) in src.items()]
            if any(
                items[2]["input"][k] != sig[k]
                for k in names
                if k != "witness_dimensions"
            ) or items[2]["novel"] != (i == u):
                raise ValueError("Lost provenance")
            row = {
                "rank": i,
                "novel": i == u,
                "input": sig,
                "result": case(items, truth[i - 1]),
            }
            if published and checked(out, idx, i) != {
                **row,
                "source": digest(out / "protocol.json"),
            }:
                raise ValueError("Replay mismatch")
            rows.append(row)
        if first or (j + 1) % 10 == 0:
            print(j + 1, flush=True)
    report = {} if first else tables(rows)
    if not published:
        store_rows(out, stamp, rows, first, report)
    for k, v in report.items():
        if (
            published
            and not render(v)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Publication mismatch")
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
