"""Intervene on pre-closure length goals and count necessary endpoint failures."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import plan
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_cone import (
    construct,
    encode,
    links,
    redraw,
    sizes,
    targets,
    topology,
    trajectory,
)
from draw_exact_witness import pairs, store_rows
from draw_panel_vectors import proposals
from draw_port_stream import checked
from guard_cut_geometry import failures
from minimum_seam_radius import individual
from plan_conditional_links import private
from predict_pair_readout import heads
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from seam_reach import floor_error
from signed_lengths import signed
from stitch_topology import structure
from train_pair_readout import backbone
from train_panel_vectors import load
from witness_obstructions import minimum_counts

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

FILES = {
    "exact_witness": "draw_exact_witness",
    "draw": "draw_conditional_links",
    "full_incidence": "full_incidence",
    "witness_obstructions": "witness_obstructions",
}
ARMS = ("predicted", "equal", "declared", "gather", "permuted")


def supplied(t, target, truth):
    names, seams, _ = plan(t)
    counts = target[0]
    lookup = dict(zip(names, sorted(counts), strict=True))
    mapping = {(n, j): (v, j) for n, v in lookup.items() for j in range(counts[v])}
    if len(seams) != len(truth):
        raise ValueError("Lost joins")
    rules = []
    for a, b, _ in seams:
        x, y = mapping[tuple(a)], mapping[tuple(b)]
        kind, donor, value, _ = truth[pair(x, y)]
        if donor not in (x, y):
            raise ValueError("Wrong side")
        rules.append(0 if kind == "seam_equal" else [kind, int(donor == y), value])
    return rules, mapping


def menus(predicted, correct):
    if not correct or len(predicted) != len(correct):
        raise ValueError("Wrong count")
    return {
        "predicted": predicted,
        "equal": [0] * len(correct),
        "declared": correct,
        "gather": [r if r and r[0] == "gather" else 0 for r in correct],
        "permuted": correct[1:] + correct[:1],
    }


def generate(net, image, t, vec, cls, old, policies):
    original = old["drawing"]
    draft = proposals(net, image, t, vec, cls, original, old["rules"])["free"]
    _, k, v = encode(net, image, trajectory(t)[None], torch.tensor([len(t)]))
    idx, nxt, _, _, _, mask = links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    base = torch.tensor(draft["start"])
    delta = torch.tensor(draft["vectors"])
    before = torch.tensor(draft["before"])
    top = topology(sizes(t), edges, len(base))
    result = {}
    for key, rules in policies.items():
        goal = targets(before, rules)
        xy = construct(delta, base, edges, kind[a], controls, goal, top)
        result[key] = redraw(
            original["geometry"], t, kind.tolist(), v[0], mask, (xy / 120).asinh()
        )
    if result["predicted"] != original:
        raise ValueError("Different initial drawing")
    return result


def counts(mapping, graph, truth, ranges, lens):
    bad = off = 0
    for a, b, _ in graph[1]:
        if a not in mapping:
            continue
        kind, donor, value, _ = truth[pair(mapping[a], mapping[b])]
        if donor == mapping[b]:
            a, b = b, a
        if mapping[a] != donor:
            raise ValueError("Wrong donor")
        bad += int(floor_error([kind, a, b, value], ranges[a], ranges[b]) > 3.000001)
        off += int(seam_line_residual(kind, lens[a], lens[b], value) > 3)
    return [bad, off]


def measure(d, source, mapping, blocks, truth):
    n = len(truth)
    if d["status"] != "ok":
        return {
            "n_seams": n,
            "rejected": 1,
            "minimum": n,
            "fixed": n,
            "over": n,
            "unblocked": 0,
            "cut": 0,
        }
    if structure(d["geometry"]) != source:
        raise ValueError("Rewired")
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    addr = {u for x, y, _ in source[1] for u in (x, y)}
    ranges = {a: individual(p.edge(a), 10.0)[0] for a in addr}
    lens = {a: p.edge(a).length() for a in addr}
    best = minimum_counts(blocks, lambda m: counts(m, source, truth, ranges, lens))[0]
    fixed, over = counts(mapping, source, truth, ranges, lens)
    if not 0 <= best <= fixed <= over <= n:
        raise ValueError("Invalid lower bound")
    return {
        "n_seams": n,
        "rejected": 0,
        "minimum": best,
        "fixed": fixed,
        "over": over,
        "unblocked": int(best == 0),
        "cut": int(bool(failures(p))),
    }


def case(ctx, i, items, ref):
    a, b, _, w = items
    parent = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
    old = parent if a["owners"]["direct"] == "joint" else a["entries"]["direct"]
    t = a["actions"]["direct"]
    target = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    correct, mapping = supplied(t, target, truth)
    policy = menus(old["rules"], correct)
    net, x, vec, cls = ctx
    draws = generate(net, x[i - 1 : i], t, vec, cls, old, policy)
    source = structure(old["drawing"]["geometry"])
    blocks = signed(source, target)
    scores = {k: measure(d, source, mapping, blocks, truth) for k, d in draws.items()}
    if scores["predicted"]["minimum"] != w["results"]["direct"]["cost"]["endpoint"]:
        raise ValueError("Changed original bound")
    return {"scores": scores, "drawings": draws, "rules": policy}


def tables(rows):
    results = []
    for novel, tag in ((True, "novel"), (False, "familiar")):
        part = [r["scores"] for r in rows if r["novel"] == novel]
        if len(part) != 42:
            raise ValueError("Wrong stratum")
        for k in ARMS:
            total = {t: sum(s[k][t] for s in part) for t in part[0][k]}
            for m in ("minimum", "unblocked", "cut"):
                diff = [s[k][m] - s["predicted"][m] for s in part]
                total[m + "_higher"] = sum(v > 0 for v in diff)
                total[m + "_lower"] = sum(v < 0 for v in diff)
            results.append({"support": tag, "method": k, "n": len(part), **total})
    return {"witness_closure.csv": results}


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
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["exact_witness"][0]
    if not (
        h["witness_obstructions"]
        == "21eab1f05755a0c33727a3a16018d2b354d7906c7a19ece0543f97fdb39bea2a"
        and all(
            src["witness_obstructions"][0]["sources"][k] == h[k]
            for k in list(FILES)[:-1]
        )
        and digest(refs) == m["refs"]
        and digest(paired / "paired.json") == m["paired"]
        and src["draw"][0]["weights"][:4]
        == [digest(p / "done.json") for p in (plain, relations, fit, prior)]
    ):
        raise ValueError("Study drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **src["witness_obstructions"][0]["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "draw_cone",
                    "draw_panel_vectors",
                    "train_panel_vectors",
                    "train_pair_readout",
                    "draw_closed_lengths",
                )
            ),
        },
        "plan": digest(Path("docs/witness-closure.md")),
        "sources": h,
    }
    out = root / "witness_closure"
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
                if any(items[-1]["input"][k] != sig[k] for k in list(FILES)[:-1]):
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
        print("Verified closure intervention")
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
