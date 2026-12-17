"""Image-only structure decoding on a common menu of emitted and runner-up options."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from local_choices import FROZEN, recover
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from repeat_typed_draw import restore
from repeat_typed_fit import ARMS, SEED
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, hstack, vstack
from seam_fragments import signature
from train_typed_links import Slots, backbone, pool

METHODS = ("restricted", "sum", "bottleneck")


def solve(search, keep, cost, maximum=False):
    obj = cost[keep]
    a = search.A[:, keep]
    lo, hi = search.lo, search.hi
    integral = np.ones(len(keep))
    ub = integral.copy()
    if maximum:
        n = len(search.keys)
        # Exactly one option is chosen per group, so each row is one selected regret.
        bound = a[:n].multiply(obj)
        a = vstack(
            [hstack([a, csc_matrix((len(lo), 1))]), hstack([bound, -np.ones((n, 1))])],
            format="csc",
        )
        lo = np.r_[lo, np.full(n, -np.inf)]
        hi = np.r_[hi, np.zeros(n)]
        integral = np.r_[integral, 0]
        ub = np.r_[ub, float(max(1.0, obj.max()))]
        obj = np.r_[np.zeros(len(keep)), 1.0]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            obj,
            integrality=integral,
            bounds=Bounds(0, ub),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if sol.status == 1 or "Solution limit reached" in str(sol.message):
        return None
    if not sol.success:
        raise ValueError("Feasible menu lost: " + str(sol.message))
    ids = keep[np.flatnonzero(np.rint(sol.x[: len(keep)]))]
    target = cost[ids].max() if maximum else cost[ids].sum()
    if abs(target - sol.fun) > 1e-5:
        raise ValueError("Inconsistent objective")
    search.unpack(ids, cost, cost)
    return ids


def select(search, choices, cost):
    small = np.array(sorted(choices["emitted"] + choices["top_one"]))
    broad = np.sort(np.r_[small, np.array(choices["top_two"], dtype=int)])
    if not np.isfinite(cost).all() or min(cost) < 0 or len(set(broad)) != len(broad):
        raise ValueError("Bad scores or menu")
    old = solve(search, small, cost)
    total = solve(search, broad, cost)
    peak = solve(search, broad, cost, True)
    if (
        old is not None
        and total is not None
        and cost[old].sum() < cost[total].sum() - 1e-5
    ):
        raise ValueError("Expansion increased optimum")
    if peak is not None:
        bound = cost[peak].max()
        if total is not None and cost[total].max() < bound - 1e-5:
            raise ValueError("Bad minimax bound")
        if total is not None and cost[total].max() <= bound:
            peak = total
        else:
            peak = solve(search, broad[cost[broad] <= bound], cost)
    return {"restricted": old, "sum": total, "bottleneck": peak}


def choose(search, bank, runs, scores, i, choices):
    if choices != recover(search, bank, runs, scores, i):
        raise ValueError("Menu replay")
    mean = np.mean([z[i - 1] for _, z in scores.values()], axis=0, dtype=float)
    z = np.mean(
        [x[i - 1] for (_, k), (x, _) in scores.items() if k == "typed"],
        axis=0,
        dtype=float,
    )
    cost, broad = search.costs(mean)
    picks = select(search, choices, cost)
    novel = set(choices["top_two"])
    proposals = [v["actions"] for r in runs.values() for v in r.values()]
    output = {}
    for k, ids in picks.items():
        if ids is None:
            output[k] = {"failure": "limit"}
            continue
        raw = search.unpack(ids, cost, broad)
        v = attach(search, raw, bank, z)
        v.update(
            maximum=float(cost[ids].max()),
            extra=len(novel.intersection(ids)),
            new=int(v["actions"] not in proposals),
        )
        output[k] = v
    return output


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    paths = [root / k for k in ("typed_draw", "typed_repeat_draw", "local_choices")]
    scripts = ("plan_typed_links", "repeat_typed_draw", "local_choices")
    src = [inputs(p, "all", s) for p, s in zip(paths, scripts, strict=True)]
    hashes = [digest(p / "all/done.json") for p in paths]
    meta = src[-1][0]
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if not (
        meta["sources"] == hashes[:2] == list(FROZEN)
        and meta["fit"] == digest(fit / "done.json")
        and cfg["paired"] == meta["paired"]
        and len(x) == 500
    ):
        raise ValueError("Wrong image bank")
    dec, bank, scores, _ = restore(root, data, plain, cfg, x)
    search = Search(dec.keys, dec.vocab)
    for k in ARMS:
        net = Slots(x.size(1), [range(j) for j in m["width"]])
        file = fit / (k + ".pt")
        if digest(file) != m["fits"][k]["hash"]:
            raise ValueError("Old weights")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        scores[SEED, k] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(bank)).numpy(),
        )
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {**meta["helpers"], **signature(scripts)},
        "sources": hashes,
        "plan": digest(Path("docs/second-choice.md")),
        "paired": cfg["paired"],
    }
    rows = []
    calls = 0
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = [f[name] for _, f in src]
        a, b, c = [checked(p, f, i) for p, (_, f) in zip(paths, src, strict=True)]
        if c["input"] != sig[:2] or b["input"] != sig[0]:
            raise ValueError("Different rank")
        runs = {str(SEED): {k: a["plans"][k] for k in ARMS}, **b["plans"]}
        plans = choose(search, bank, runs, scores, i, c["choices"])
        rows.append({"rank": i, "input": sig, "plans": plans})
        calls += int(plans["sum"].get("maximum") != plans["bottleneck"].get("maximum"))
        if i % 25 == 0:
            print("draw", i, "different peaks", calls, flush=True)
    seal(root / "second_choice", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
