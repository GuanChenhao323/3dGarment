"""Use all correction orders to attribute the gain from supplying gather instructions."""

import argparse
import json
from itertools import permutations
from pathlib import Path

import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_exact_witness import pairs, store_rows
from draw_port_stream import checked
from plan_conditional_links import private
from predict_pair_readout import heads
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from signed_lengths import signed
from stitch_topology import structure
from train_pair_readout import backbone
from train_panel_vectors import load
from witness_closure import generate, measure, supplied

from sewable.gen.stitch_program import compact

SRC = {
    "witness_closure": "witness_closure",
    "exact_witness": "draw_exact_witness",
    "draw": "draw_conditional_links",
    "full_incidence": "full_incidence",
}
FACTORS = ("site", "direction", "amount")
ARMS = ("predicted", "s", "d", "sd", "a", "sa", "da", "sda")
SOURCE = "3867676eaeb7ad91313eabb1314da772271bab02d3b7a45871eee852259182e4"


def switch(p, t, k):
    if not t:
        return 0 if k & 1 else p
    if not p:
        return ["gather", t[1], t[2] if k & 4 else 1.1] if k & 1 else 0
    return ["gather", t[1] if k & 2 else p[1], t[2] if k & 4 else p[2]]


def policies(p, t):
    if (
        not p
        or len(p) != len(t)
        or any(
            r and (r[0] != "gather" or r[1] not in (0, 1) or r[2] < 1.1) for r in p + t
        )
    ):
        raise ValueError("Invalid gather list")
    return {
        key: [switch(x, y, k) for x, y in zip(p, t, strict=True)]
        for k, key in enumerate(ARMS)
    }


def effects(v):
    if len(v) != 8:
        raise ValueError("Need all combinations")
    values = [0] * 3
    for order in permutations(range(3)):
        k = 0
        for f in order:
            nxt = k | (1 << f)
            values[f] += v[k] - v[nxt]
            k = nxt
    if sum(values) != 6 * (v[0] - v[-1]):
        raise ValueError("Lost interaction")
    return values


def case(ctx, i, items, ref):
    prev, a, b, _ = items
    parent = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
    old = parent if a["owners"]["direct"] == "joint" else a["entries"]["direct"]
    t = a["actions"]["direct"]
    target = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    correct, mapping = supplied(t, target, truth)
    if (
        correct != prev["rules"]["declared"]
        or old["rules"] != prev["rules"]["predicted"]
    ):
        raise ValueError("Changed source")
    p = old["rules"]
    q = prev["rules"]["gather"]
    rules = policies(p, q)
    net, x, vec, cls = ctx
    owners = {}
    unique = {}
    for k, v in rules.items():
        owners[k] = unique.setdefault(compact(v), k)
    draws = generate(
        net, x[i - 1 : i], t, vec, cls, old, {k: rules[k] for k in unique.values()}
    )
    src = structure(old["drawing"]["geometry"])
    blocks = signed(src, target)
    vals = {k: measure(d, src, mapping, blocks, truth) for k, d in draws.items()}
    scores = {k: vals[owners[k]] for k in ARMS}
    for k, control in (("predicted", "predicted"), ("sda", "gather")):
        if (
            scores[k] != prev["scores"][control]
            or draws[owners[k]] != prev["drawings"][control]
        ):
            raise ValueError("Different control")
    stats = {
        "actual": sum(map(bool, q)),
        "predicted": sum(map(bool, p)),
        "shared": sum(bool(u and v) for u, v in zip(p, q, strict=True)),
        "reversed": sum(
            bool(u and v and u[1] != v[1]) for u, v in zip(p, q, strict=True)
        ),
    }
    return {
        "scores": scores,
        "owners": owners,
        "draws": draws,
        "rules": rules,
        "stats": stats,
    }


def tables(rows):
    totals = []
    changes = []
    labels = []
    for novel, tag in ((True, "novel"), (False, "familiar")):
        part = [r for r in rows if r["novel"] == novel]
        if len(part) != 42:
            raise ValueError("Lost designs")
        labels.append(
            {
                "support": tag,
                **{k: sum(r["stats"][k] for r in part) for k in part[0]["stats"]},
            }
        )
        for arm in ARMS:
            totals.append(
                {
                    "support": tag,
                    "arm": arm,
                    "n": len(part),
                    **{
                        k: sum(r["scores"][arm][k] for r in part)
                        for k in part[0]["scores"][arm]
                    },
                }
            )
        for metric in ("minimum", "fixed", "over", "cut", "unblocked"):
            v = [effects([r["scores"][k][metric] for k in ARMS]) for r in part]
            for k, x in zip(FACTORS, zip(*v, strict=True), strict=True):
                changes.append(
                    {
                        "support": tag,
                        "metric": metric,
                        "factor": k,
                        "reduction_x6": sum(x),
                        "decreased": sum(t > 0 for t in x),
                        "increased": sum(t < 0 for t in x),
                    }
                )
    return {
        "factor_counts.csv": labels,
        "factor_effects.csv": changes,
        "factor_scores.csv": totals,
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    root,
    paired,
    refs,
    first,
    published,
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in SRC.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    a = src["witness_closure"][0]
    m = src["exact_witness"][0]
    if not (
        h["witness_closure"] == SOURCE
        and all(a["sources"][k] == h[k] for k in list(SRC)[1:])
        and digest(refs) == m["refs"]
        and digest(paired / "paired.json") == m["paired"]
        and src["draw"][0]["weights"][:4]
        == [digest(p / "done.json") for p in (plain, relations, fit, prior)]
    ):
        raise ValueError("Study drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {**a["helpers"], **signature(SRC.values())},
        "plan": digest(Path("docs/gather-factors.md")),
        "sources": h,
    }
    out = root / "gather_factors"
    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if old != stamp:
            raise ValueError("Changed protocol")
    else:
        net, x, cfg = backbone(features, data, serial, plain, "val")
        vec, small = load(prior, cfg, plain, relations, fit)
        if small or len(x) != 500 or cfg["paired"] != m["paired"]:
            raise ValueError("Wrong fit")
        ctx = net, x, vec, heads(relations, plain, cfg)
    truth = cohort(paired, refs)
    order = pairs(root, src["full_incidence"][1], truth)
    rows = []
    for j, (u, v) in enumerate(order[:2] if first else order):
        for i in (u, v):
            name = f"case_{i:03d}.json"
            sig = {k: f[name] for k, (_, f) in src.items()}
            if published:
                r = checked(out, index, i)
            else:
                items = [checked(root / k, f, i) for k, (_, f) in src.items()]
                if any(items[0]["input"][k] != sig[k] for k in list(SRC)[1:]):
                    raise ValueError("Mixed inputs")
                r = {
                    "rank": i,
                    "input": sig,
                    "novel": i == u,
                    **case(ctx, i, items, truth[i - 1]),
                }
            if r["input"] != sig or r["novel"] != (i == u):
                raise ValueError("Bad pair")
            rows.append(r)
        if not published and (first or (j + 1) % 10 == 0):
            print("constructed pairs", j + 1, flush=True)
    t = {} if first else tables(rows)
    if published:
        for k, records in t.items():
            if any(
                render(records) != f.read_bytes()
                for f in (out / "all" / k, Path("reports") / k)
            ):
                raise ValueError("Changed totals")
        print("Verified factorial study")
    else:
        store_rows(out, stamp, rows, first, t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
