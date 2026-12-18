"""Rank feasible stitch graphs before constructing outlines. No development targets."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import compile_actions
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_edge_budgets import FIT, SPEC, estimate, hidden, protocol, read_fit
from fit_stitch_address_table import load, predict
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import WIDTH, Search
from seam_fragments import signature

from sewable.check.seamline import seam_line_residual

BUDGET = "d0ac5eaa08b0ecad20d375cff6a8e32732078998a2f522cfee7126365ff74e93"
PLANS = "ba255856330d6335df1b80054a2685f8ede2519a518cbff4db827e2049031ec1"
SEARCH = "1444f149ef55aac64a2ad16ce1cf89c6e10eb608bbf744170258299795df7c5c"
METHODS = (
    "joint",
    "declared",
    "measured",
    "equal",
    "shift",
    "uncentered",
    "length_only",
)


def penalty(a, b, code):
    if not all(math.isfinite(v) and v > 0 for v in (a, b)):
        raise ValueError("Invalid cut budget")
    if code == 0:
        d = abs(a - b)
    else:
        k, side, value = code
        if side not in (0, 1) or k not in ("gather", "ease"):
            raise ValueError("Unknown operation")
        d = seam_line_residual(k, b if side else a, a if side else b, value)
    return min(1.0, max(0.0, (d - 3.0) / 10.0))


def score(links, lengths, codes, fine):
    if not links or not math.isfinite(fine):
        raise ValueError("Invalid plan")
    costs = {}
    for name, seq in (
        ("declared", codes["procedure"]),
        ("measured", codes["length"]),
        ("equal", [0] * len(links)),
    ):
        raw = np.zeros(3)
        for (a, b, _), code in zip(links, seq, strict=True):
            raw += [
                penalty(x, y, code) for x, y in zip(lengths[a], lengths[b], strict=True)
            ]
        costs[name] = fine + raw[0] - raw[1]
        if name == "declared":
            costs["shift"] = fine + raw[2] - raw[1]
            costs["uncentered"] = fine + raw[0]
            costs["length_only"] = raw[0] / len(links)
    if not all(map(math.isfinite, costs.values())):
        raise ValueError("Invalid ranking")
    return costs


def attach(v, search, params, x, tables, cache):
    selected = {}
    sizes = {}
    links = []
    budgets = {}
    panel_rows = {}
    for g, (key, j) in enumerate(zip(search.keys, v["picks"], strict=True)):
        if not j:
            continue
        option = search.vocab[g][j]
        selected[key] = option
        if len(key) == 1:
            p = key[0]
            sizes[p] = len(option)
            if not any(option):
                continue
            token = f"g{g}_{j}"
            if token not in cache:
                first, mean = estimate(params[token], x[0])
                shifted, _ = estimate(params[token], x[1])
                cache[token] = np.stack([first, mean, shifted], axis=1).tolist()
            panel_rows[p] = {"mask": option, "lengths": cache[token], "key": token}
            for e, lens in zip(
                [e for e, t in enumerate(option) if t], cache[token], strict=True
            ):
                budgets[p, e] = lens
        else:
            for i, k, f in option:
                a, b = (key[0], i), (key[1], k)
                links.append([b, a, f % 2] if f >= 2 else [a, b, f % 2])
    if (
        compile_actions(selected) != v["actions"]
        or set(budgets) != {e for s in links for e in s[:2]}
        or len(budgets) != 2 * len(links)
    ):
        raise ValueError("Address mismatch")
    g = {
        "panels": [{"name": k, "edges": [None] * n} for k, n in sizes.items()],
        "stitches": links,
    }
    codes, cover = predict(g, tables)
    return {
        **v,
        "budgets": panel_rows,
        "links": links,
        "coverage": cover,
        "codes": codes,
        "costs": score(links, budgets, codes, v["fine"]),
    }


def pool(search, z, base, reuse):
    fine, broad = search.costs(z)
    init = np.asarray(base["picks"]) + search.offsets[:-1]
    start = search.unpack(init, fine, broad)
    if (
        start["actions"] != base["actions"]
        or abs(start["fine"] - base["regret"]) > 1e-5
    ):
        raise ValueError("Wrong first plan")
    if reuse is not None:
        candidates = reuse["plans"]["graphs"]["candidates"]
        if not candidates or candidates[0]["picks"] != start["picks"]:
            raise ValueError("Different stored plan")
        for v in candidates:
            replay = search.unpack(
                search.offsets[:-1] + np.asarray(v["picks"]), fine, broad
            )
            if (
                replay["actions"] != v["actions"]
                or abs(replay["fine"] - v["fine"]) > 1e-5
            ):
                raise ValueError("Changed scores")
        return candidates, reuse["plans"]["graphs"]["stop"]
    candidates = [start]
    masks = [np.isin(search.codes, search.codes[init])]
    while len(candidates) < WIDTH:
        ids, err = search.next_plan(fine, masks, candidates[-1]["fine"])
        if err:
            return candidates, err
        candidates.append(search.unpack(ids, fine, broad))
        masks.append(np.isin(search.codes, search.codes[ids]))
    return candidates, "width"


@torch.no_grad()
def run(features, data, serial, plain, paired, root, proposals, fit, first):
    private(root)
    net, keys, vocab, x, cfg, h = hidden(features, data, serial, plain, root, "val")
    plans = root / "plans"
    budget = root / "edge_budget_fit"
    m, ff = inputs(plans, "all", "plan_conditional_links")
    prev, pf = inputs(proposals, "all", "propose_bundle_graphs")
    # The 8B lookup and structural model have distinct study manifests.
    lookup_data = fit.parent.parent / "paired"
    for arm in ("geometry", "program"):
        name = arm + ".train.jsonl"
        if digest(paired / name) != digest(lookup_data / name):
            raise ValueError("Incompatible training files")
    tables = load(lookup_data, fit, "all")
    _, weights = read_fit(budget, "all")
    if not (
        read(budget / "protocol.json") == protocol(data, paired, cfg)
        and m["fit"] == prev["fit"] == FIT
        and prev["width"] == WIDTH == 4
        and [digest(p / "all/done.json") for p in (plans, proposals, budget)]
        == [PLANS, SEARCH, BUDGET]
    ):
        raise ValueError("Changed model")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "helpers": {
            **m["helpers"],
            **prev["helpers"],
            **signature(
                (
                    "plan_conditional_links",
                    "propose_bundle_graphs",
                    "marginal_draw",
                    "fit_stitch_address_table",
                    "fit_edge_budgets",
                )
            ),
        },
        "inputs": [PLANS, SEARCH, BUDGET, digest(fit / "all/done.json")],
        "paired": cfg["paired"],
        "seam": digest(Path("sewable/check/seamline.py")),
    }
    logits = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    h = h / weights["scale"]
    search = Search(keys, vocab)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        base = checked(plans, ff, i)["plans"]["joint"]
        old = checked(proposals, pf, i) if i > 112 else None
        choices, stop = pool(search, logits[i - 1], base, old)
        cache = {}
        candidates = [
            attach(v, search, weights, (h[i - 1], h[i % 500]), tables, cache)
            for v in choices
        ]
        pick = {"joint": 0}
        for k in METHODS[1:]:
            pick[k] = min(
                range(len(candidates)), key=lambda j: candidates[j]["costs"][k]
            )
        rows.append(
            {
                "rank": i,
                "input": [ff[name], pf.get(name)],
                "candidates": candidates,
                "pick": pick,
                "stop": stop,
            }
        )
        if i % 100 == 0:
            print("ranked", i, flush=True)
    out = root / "edge_budget_plans"
    seal(out, stamp, rows, first)
    print(
        "changed",
        {k: sum(r["pick"][k] != 0 for r in rows) for k in METHODS},
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "paired",
        "root",
        "proposals",
        "fit",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
