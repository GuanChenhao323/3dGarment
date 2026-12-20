"""Propose distinct feasible sewing structures by cost per additional group choice."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_edge_budgets import hidden
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from propose_bundle_graphs import Search
from rank_seam_probability import PLANS
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, vstack
from seam_fragments import signature

SPEC = Path("docs/option-ratio.md")
ARMS = ("sum", "base", "new")
EPS = 1e-6


def profile(s, ids):
    return tuple(s.codes[ids].tolist())


def ratio(s, cost, prev, warm, mode):
    if mode not in ARMS[1:]:
        raise ValueError("Missing denominator")
    excluded = np.array([np.isin(s.codes, s.codes[t]) for t in prev])
    gain = ~np.isin(s.ind, np.concatenate(prev if mode == "new" else prev[:1]))

    def allowed(ids):
        return gain[ids].any() and not np.any(excluded[:, ids].all(axis=1))

    mat = vstack(
        [s.A, csc_matrix(excluded), csc_matrix(gain.reshape(1, -1))], format="csc"
    )
    lo = np.r_[s.lo, np.full(len(prev), -np.inf), 1.0]
    hi = np.r_[s.hi, np.full(len(prev), len(s.keys) - 1.0), np.inf]
    origin = cost[prev[0]].sum()
    incumbent = next((t for t in warm if allowed(t)), None)
    history = []
    q = 0.0
    for _ in range(32):
        adjusted = cost - q * gain
        normalized = adjusted - np.minimum.reduceat(adjusted, s.offsets[:-1])[s.groups]
        upper = normalized[incumbent].sum() if incumbent is not None else np.inf
        keep = np.flatnonzero(normalized <= upper + EPS)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            res = milp(
                normalized[keep],
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(mat[:, keep], lo, hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if res.status in (1, 2):
            if res.status == 2 and incumbent is not None:
                raise ValueError("Lost feasible start")
            history.append({"status": int(res.status)})
            return None, "limit" if res.status == 1 else "exhausted", history
        if not res.success or abs(res.fun - res.mip_dual_bound) > EPS:
            raise RuntimeError(res.message)
        ids = keep[np.flatnonzero(np.rint(res.x))]
        lhs = mat @ np.isin(s.ind, ids).astype(int)
        if (
            np.any(lhs < lo)
            or np.any(lhs > hi)
            or not allowed(ids)
            or abs(normalized[ids].sum() - res.fun) > EPS
        ):
            raise ValueError("Invalid linear solution")
        delta = float(cost[ids].sum() - origin)
        count = int(gain[ids].sum())
        reduced = delta - q * count
        history.append(
            {
                "q": q,
                "cost": delta,
                "gain": count,
                "residual": reduced,
                "columns": len(keep),
            }
        )
        if delta < -EPS or (
            incumbent is not None and len(history) > 1 and reduced > EPS
        ):
            raise ValueError("Nonminimal baseline or unstable ratio")
        if abs(reduced) <= EPS:
            return ids, None, history
        incumbent = ids
        q = delta / count
    return None, "iterations", history


def propose(s, z, row):
    fine, broad = s.costs(z)
    original = [s.offsets[:-1] + v["picks"] for v in row["candidates"]]

    def plan(ids):
        r = s.unpack(ids, fine, broad)
        return {k: r[k] for k in ("picks", "actions", "fine")}

    if len({profile(s, t) for t in original}) != 4:
        raise ValueError("Expected four distinct plans")
    base = [plan(t) for t in original]
    for b, v in zip(base, row["candidates"], strict=True):
        if b["actions"] != v["actions"] or abs(b["fine"] - v["fine"]) > 1e-5:
            raise ValueError("Frozen logit replay")
    result = {"sum": {"candidates": base, "stop": "width", "steps": []}}
    second = ratio(s, fine, original[:1], original, "new")
    for mode in ARMS[1:]:
        ids = original[:1]
        steps = []
        stop = "width"
        while len(ids) < 4:
            t, reason, log = (
                second if len(ids) == 1 else ratio(s, fine, ids, original, mode)
            )
            steps.append(log)
            if reason:
                stop = reason
                break
            ids.append(t)
        result[mode] = {
            "candidates": [plan(t) for t in ids],
            "stop": stop,
            "steps": steps,
        }
    return result


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    p = root / "edge_budget_plans"
    a, files = inputs(p, "all", "rank_edge_budgets")
    net, keys, vocab, x, cfg, _ = hidden(features, data, serial, plain, root, "val")
    if digest(p / "all/done.json") != PLANS or cfg["paired"] != a["paired"]:
        raise ValueError("Different image features")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "plans": PLANS,
        "paired": cfg["paired"],
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "rank_edge_budgets",
                    "fit_edge_budgets",
                    "propose_bundle_graphs",
                    "decode_boundary_bundles",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                )
            ),
        },
    }
    s = Search(keys, vocab)
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    rows = []
    for i in PILOT if first else range(1, 501):
        plans = propose(s, z[i - 1], checked(p, files, i))
        rows.append({"rank": i, "input": files[f"case_{i:03d}.json"], "plans": plans})
        if i % 50 == 0:
            print("proposed", i, flush=True)
    out = root / "option_ratio"
    seal(out, stamp, rows, first)
    print(
        "sizes",
        {k: sum(len(r["plans"][k]["candidates"]) for r in rows) for k in ARMS},
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
