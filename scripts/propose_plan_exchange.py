"""Select four structural proposals before loading evaluation data."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from audit_ratio_assembly import PRED, switch_decisions
from compare_vertex_transfer import inputs
from draw_port_components import footprint
from draw_port_stream import checked
from fit_edge_budgets import hidden
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from propose_bundle_graphs import Search
from propose_option_ratio import profile
from seam_fragments import signature

SPEC = Path("docs/plan-exchange.md")
METHODS = ("anchor", "any")


def select(dec, ranked, catalog, original, mode):
    if mode not in METHODS:
        raise ValueError("Invalid restriction")
    eligible = [
        t
        for t in ranked
        if mode == "any" or t in original or any(0 in p for p in catalog[t])
    ]
    chosen = [original[0]]
    used = {profile(dec, np.asarray(original[0]))}
    for ids in eligible:
        key = profile(dec, np.asarray(ids))
        if key not in used:
            chosen.append(ids)
            used.add(key)
            if len(chosen) == 4:
                break
    if len(chosen) != 4:
        raise ValueError("Insufficient outputs")
    return chosen, len(eligible)


def exchange(dec, ports, logits, inputs):
    fine, broad = dec.costs(logits)
    rows = [dec.offsets[:-1] + p["picks"] for p in inputs]
    original = [tuple(c.tolist()) for c in rows]
    catalog = {key: [] for key in original}
    for c, v in zip(rows, inputs, strict=True):
        r = dec.unpack(c, fine, broad)
        if (
            len(rows) != 4
            or r["actions"] != v["actions"]
            or abs(r["fine"] - v["fine"]) > 1e-6
        ):
            raise ValueError("Wrong image or proposals")
    for a, b in permutations(range(4), 2):
        for c in switch_decisions(dec, ports, rows[a], rows[b]):
            catalog.setdefault(tuple(c.tolist()), []).append([a, b])
    ranked = sorted(catalog, key=lambda t: (float(fine[list(t)].sum()), t))
    if fine[list(ranked[0])].sum() < inputs[0]["fine"] - 1e-6:
        raise ValueError("Improvement over frozen optimum")
    result = {}
    for mode in METHODS:
        chosen, n = select(dec, ranked, catalog, original, mode)
        outputs = []
        for t in chosen:
            item = dec.unpack(np.array(t), fine, broad)
            outputs.append(
                {
                    "actions": item["actions"],
                    "picks": item["picks"],
                    "fine": item["fine"],
                    "original": original.index(t) if t in original else -1,
                    "pairs": catalog[t],
                }
            )
        result[mode] = {"n": n, "outputs": outputs}
    return {"methods": result, "catalog": [[t, catalog[t]] for t in ranked]}


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    p = root / "option_ratio"
    a, files = inputs(p, "all", "propose_option_ratio")
    net, keys, vocab, x, cfg, _ = hidden(features, data, serial, plain, root, "val")
    if digest(p / "all/done.json") != PRED or a["paired"] != cfg["paired"]:
        raise ValueError("Changed prediction input")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "pred": PRED,
        "paired": cfg["paired"],
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "audit_ratio_assembly",
                    "propose_option_ratio",
                    "draw_port_components",
                    "fit_edge_budgets",
                    "marginal_draw",
                )
            ),
        },
    }
    dec = Search(keys, vocab)
    ports = footprint(dec)
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    rows = []
    for i in PILOT if first else range(1, 501):
        plans = checked(p, files, i)["plans"]["new"]["candidates"]
        out = exchange(dec, ports, z[i - 1], plans)
        rows.append({"rank": i, "input": files[f"case_{i:03d}.json"], **out})
    dest = root / "plan_exchange"
    seal(dest, stamp, rows, first)
    print(digest(dest / ("first" if first else "all") / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
