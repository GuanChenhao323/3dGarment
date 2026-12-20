"""Decode one legal graph, permitting a single retrieved source of extra decisions."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_edge_budgets import hidden
from fit_stitch_address_table import load, predict
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from propose_bundle_graphs import Search
from rank_seam_probability import PLANS
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, csc_matrix
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SPEC = Path("docs/borrow-options.md")
NEIGHBORS = "3ae76264cd02ace1afc5874fe612a15f9345122738b2262b731deda0419bf20a"
ARMS = ("joint", "closed", "visual", "one", "many", "shift")


def choose(s, menu, rows, score, mode):
    if mode not in ARMS[1:] or not np.isfinite(score).all():
        raise ValueError("Invalid selector")
    common = mode in ("visual", "one", "shift")
    allow = menu.copy()
    if mode != "closed":
        allow[rows] = True
    cols = np.flatnonzero(allow)
    cost = -score[cols]
    a = s.A[:, cols]
    lo, hi = s.lo, s.hi
    if common:
        outside = np.flatnonzero(~menu[cols])
        new = cols[outside]
        support = rows[:, s.groups[new]] == new
        charge = csc_matrix(
            (np.ones(len(new)), (np.arange(len(new)), outside)),
            shape=(len(new), len(cols)),
        )
        # One unit of continuous source mass. A new integral choice forces
        # the entire unit onto compatible sources simultaneously.
        a = bmat(
            [
                [a, None],
                [charge, -csc_matrix(support.T, dtype=float)],
                [None, csc_matrix(np.ones((1, len(rows))))],
            ],
            format="csc",
        )
        lo = np.r_[lo, np.full(len(new), -np.inf), 1.0]
        hi = np.r_[hi, np.zeros(len(new)), 1.0]
        cost = np.r_[cost, np.zeros(len(rows))]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        res = milp(
            cost,
            integrality=(np.arange(len(cost)) < len(cols)).astype(int),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if res.status == 1:
        return None, None
    if not res.success or abs(res.fun - res.mip_dual_bound) > 1e-6:
        raise RuntimeError(res.message)
    ids = cols[np.flatnonzero(np.rint(res.x[: len(cols)]))]
    if (
        len(ids) != len(s.keys)
        or not np.array_equal(s.groups[ids], np.arange(len(ids)))
        or abs(score[ids].sum() + res.fun) > 1e-6
    ):
        raise ValueError("Plan objective drift")
    missing = ids[~menu[ids]]
    donors = []
    if len(missing):
        ready = rows[:, s.groups[missing]] == missing
        if not ready.any(0).all():
            raise ValueError("Missing option not supplied")
        donors = np.flatnonzero(ready.all(1)).tolist()
        if common and not donors:
            raise ValueError("No single supporting design")
    return ids, donors


def attach(s, ids, fine, broad, tables):
    plan = s.unpack(ids, fine, broad)
    budgets = {}
    links = []
    for key, opts, j in zip(s.keys, s.vocab, plan["picks"], strict=True):
        if not j:
            continue
        if len(key) == 1:
            budgets[key[0]] = {"mask": opts[j]}
        else:
            for i, k, f in opts[j]:
                a, b = (key[0], i), (key[1], k)
                links.append([b, a, f % 2] if f >= 2 else [a, b, f % 2])
    obj = {
        "panels": [
            {"name": k, "edges": [None] * len(t["mask"])} for k, t in budgets.items()
        ],
        "stitches": links,
    }
    codes, coverage = predict(obj, tables)
    return {
        **plan,
        "links": links,
        "budgets": budgets,
        "codes": codes,
        "coverage": coverage,
    }


def decode(s, z, original, y, near, shift, tables):
    fine, broad = s.costs(z)
    ids = [s.offsets[:-1] + c["picks"] for c in original["candidates"]]
    menu = np.isin(s.ind, np.concatenate(ids))
    result = {"joint": attach(s, ids[0], fine, broad, tables)}
    v = original["candidates"][0]
    if abs(result["joint"]["fine"] - v["fine"]) > 1e-5 or any(
        compact(result["joint"][k]) != compact(v[k])
        for k in ("actions", "links", "codes", "coverage")
    ):
        raise ValueError("Different baseline")
    q = np.exp(-fine)
    q = q / np.add.reduceat(q, s.offsets[:-1])[s.groups]
    for mode in ARMS[1:]:
        refs = shift if mode == "shift" else near
        rows = y[refs]
        votes = np.bincount(rows.flatten(), minlength=len(q)) / len(rows)
        score = q if mode == "visual" else (q + votes) * 0.5
        pred, donors = choose(s, menu, rows, score, mode)
        if pred is None:
            result[mode] = {"failure": "node_limit"}
            continue
        if score[pred].sum() + 1e-6 < max(score[t].sum() for t in ids):
            raise ValueError("Pool anchor outscored solution")
        result[mode] = {
            **attach(s, pred, fine, broad, tables),
            "extra": pred[~menu[pred]].tolist(),
            "common_sources": [refs[j] for j in donors],
            "agreement": float(score[pred].sum()),
        }
    return result


@torch.no_grad()
def run(features, data, serial, plain, paired, root, fit):
    private(root)
    p = root / "edge_budget_plans"
    f = root / "port_components"
    a, af = inputs(p, "all", "rank_edge_budgets")
    c, cf = inputs(f, "all", "draw_port_components")
    net, keys, vocab, x, cfg, _ = hidden(features, data, serial, plain, root, "val")
    src = fit.parent.parent / "paired"
    if not (
        digest(p / "all/done.json") == PLANS
        and digest(f / "all/done.json") == NEIGHBORS
        and digest(fit / "all/done.json") == a["inputs"][3]
        and digest(src / "program.train.jsonl")
        == digest(paired / "program.train.jsonl")
        and cfg["paired"]
        == a["paired"]
        == c["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Study mismatch")
    tables = load(src, fit, "all")
    ks, vs, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([keys, vocab]) != compact([ks, vs]):
        raise ValueError("Dictionary drift")
    y = y.numpy()
    s = Search(keys, vocab)
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "sources": [PLANS, NEIGHBORS, a["inputs"][3]],
        "paired": cfg["paired"],
        "helpers": {
            **a["helpers"],
            **c["helpers"],
            **signature(
                (
                    "rank_edge_budgets",
                    "draw_port_components",
                    "fit_edge_budgets",
                    "fit_stitch_address_table",
                    "rank_seam_probability",
                )
            ),
        },
    }
    out = root / "borrow_options"
    for first in (True, False):
        rows = []
        for i in PILOT if first else range(1, 501):
            other = (i - 1 + 250) % 500 + 1
            k = f"case_{i:03d}.json"
            own = checked(f, cf, i)
            shift = checked(f, cf, other)["neighbors"]
            if own["rotated"] != shift[:8] or any(
                len(set(r)) != 64 or min(r) < 0 or max(r) >= len(y)
                for r in (own["neighbors"], shift)
            ):
                raise ValueError("Retrieval drift")
            plans = decode(
                s, z[i - 1], checked(p, af, i), y, own["neighbors"], shift, tables
            )
            rows.append(
                {
                    "rank": i,
                    "input": [af[k], cf[k], cf[f"case_{other:03d}.json"]],
                    "plans": plans,
                }
            )
        seal(out, stamp, rows, first)
        print(digest(out / ("first" if first else "all") / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root", "fit"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
