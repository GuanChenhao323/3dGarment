"""Add separate or joint image neighbor evidence to a fixed panel menu."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from anonymous_cover import Rows
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from incident_groups import Context
from local_choices import FROZEN, recover
from marginal_draw import seal
from measure_recombination import menus
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from repeat_typed_draw import restore
from repeat_typed_fit import ARMS, SEED
from scipy.optimize import Bounds, LinearConstraint, milp
from seam_fragments import signature
from train_typed_links import Slots, backbone, pool

RULES = ("filter", "separate", "joint")
BASE = "2efb016609a047637542d6c5b4d7a38d0998a0f18c857dc8d4f84fa4ec74c59f"


def nearest(train, query, k=32):
    def unit(x):
        norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        if not torch.isfinite(norm).all() or (norm == 0).any():
            raise ValueError("Invalid descriptor")
        return x / norm

    sim = (unit(query) @ unit(train).T).numpy()
    return np.argsort(-sim, axis=1, kind="stable")[:, :k]


def build(ctx, keep, neighbors, base):
    s = ctx.s
    rows = Rows(len(keep))
    group = s.groups[keep]
    code = ctx.code[keep]
    z = ctx.code[neighbors]
    sep = -np.log1p((z[:, group] == code).sum(axis=0))
    joint = []
    opts = [np.flatnonzero(group == i) for i in range(len(s.keys))]
    for ix, pat in ctx.patterns:
        for j, g in enumerate(ix):
            pat = pat[np.isin(pat[:, j], code[opts[g]])]
        if not len(pat):
            return None
        sel = np.array([rows.variable() for _ in pat])
        rows.add(sel, lo=1, hi=1)
        joint.extend(
            -np.log1p((z[:, None, ix] == pat[None, :, :]).all(axis=-1).sum(axis=0))
        )
        for j, g in enumerate(ix):
            local = opts[g]
            for v in np.unique(code[local]):
                rows.add(local[code[local] == v], sel[pat[:, j] == v])
    system = rows.stack(s.A[:, keep], s.lo, s.hi)
    zeros = np.zeros(len(joint))
    return system, {
        "filter": np.r_[base[keep], zeros],
        "separate": np.r_[base[keep] + sep, zeros],
        "joint": np.r_[base[keep], joint],
    }


def vote(ctx, ids, neighbors, rule):
    a = ctx.code[neighbors] == ctx.code[ids]
    if rule == "separate":
        return float(np.log1p(a.sum(axis=0)).sum())
    if rule == "joint":
        return float(
            sum(np.log1p(a[:, ix].all(axis=1).sum()) for ix, _ in ctx.patterns)
        )
    if rule != "filter":
        raise ValueError(rule)
    return 0.0


def choose(ctx, keep, neighbors, base):
    s = ctx.s
    model = build(ctx, keep, neighbors, base)
    if model is None:
        return {r: {"failure": "infeasible"} for r in RULES}
    (a, lo, hi), costs = model
    plans = {}
    for rule, obj in costs.items():
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            sol = milp(
                obj,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(a, lo, hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if sol.status in (1, 2) or "Solution limit reached" in str(sol.message):
            plans[rule] = {"failure": "infeasible" if sol.status == 2 else "limit"}
            continue
        if not sol.success:
            raise ValueError(sol.message)
        x = np.rint(sol.x)
        ids = keep[x[: len(keep)] == 1]
        p = s.unpack(ids, base, base)
        evidence = vote(ctx, ids, neighbors, rule)
        if (
            ctx.misses(ids)
            or np.any(a @ x < lo)
            or np.any(a @ x > hi)
            or abs(p["fine"] - evidence - sol.fun) > 1e-5
        ):
            raise ValueError("Invalid vote")
        plans[rule] = {
            "actions": p["actions"],
            "picks": p["picks"],
            "regret": p["fine"],
            "vote": evidence,
        }
    for r, p in plans.items():
        for q in plans.values():
            if "actions" not in q:
                continue
            if p.get("failure") == "infeasible":
                raise ValueError("Shared support changed")
            if (
                "actions" in p
                and p["regret"] - p["vote"]
                > q["regret"]
                - vote(ctx, s.offsets[:-1] + q["picks"], neighbors, r)
                + 1e-5
            ):
                raise ValueError("Better alternative")
    return plans


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first):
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

    _, train, t = backbone(features, data, serial, plain, "train")
    if t != cfg or len(train) != 10000:
        raise ValueError("Different split")
    keys, vocab, y, _ = train_rows(data, paired, cfg, len(train))
    if keys != search.keys or vocab != search.vocab:
        raise ValueError("Changed vocabulary")
    base = root / "second_choice"
    bm, bi = inputs(base, "all", "second_choice")
    if digest(base / "all/done.json") != BASE or bm["sources"] != hashes:
        raise ValueError("Baseline changed")
    ctx = Context(search, y.numpy(), "mask")
    nn = nearest(train, x)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    *scripts,
                    "incident_groups",
                    "boundary_bundles",
                    "measure_recombination",
                    "second_choice",
                )
            ),
        },
        "sources": hashes,
        "plan": digest(Path("docs/incident-votes.md")),
        "paired": cfg["paired"],
    }
    rows = []
    stamp["base"] = BASE
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = [f[name] for _, f in src]
        a, b, c = [checked(p, f, i) for p, (_, f) in zip(paths, src, strict=True)]
        if c["input"] != sig[:2] or b["input"] != sig[0]:
            raise ValueError("Different rank")
        runs = {str(SEED): {k: a["plans"][k] for k in ARMS}, **b["plans"]}

        if recover(search, bank, runs, scores, i) != c["choices"]:
            raise ValueError("Menu changed")
        keep = dict(menus(search, c["choices"]))["top_two"]
        mean = np.mean([z[i - 1] for _, z in scores.values()], axis=0, dtype=float)
        cost = search.costs(mean)[0]
        old = checked(base, bi, i)
        v = old["plans"]["sum"]
        ids = search.offsets[:-1] + v["picks"]
        if old["input"] != sig or abs(cost[ids].sum() - v["fine"]) > 1e-5:
            raise ValueError("Baseline mismatch")
        plans = choose(ctx, keep, y.numpy()[nn[i - 1]], cost)
        p = plans["filter"]
        if ("regret" in p and p["regret"] < v["fine"] - 1e-5) or (
            not ctx.misses(ids)
            and (
                p.get("failure") == "infeasible"
                or p.get("regret", 0) > v["fine"] + 1e-5
            )
        ):
            raise ValueError("Wrong restricted optimum")
        rows.append(
            {
                "rank": i,
                "input": sig,
                "baseline": bi[name],
                "neighbors": nn[i - 1].tolist(),
                "plans": plans,
            }
        )
        if i % 25 == 0:
            print("selected", i, flush=True)
    seal(root / "incident_votes", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
