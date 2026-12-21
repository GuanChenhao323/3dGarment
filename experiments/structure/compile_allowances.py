"""Compile bounded ease into reusable commands from oriented local sewing graphs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import related_panel_shapes as source
from sewable.gen.stitch_program import compact, expand

STUDY = "compiled_allowances"
SPEC = Path("docs/compile-allowances.md")
METHODS = ("mode", "program", "open", "direction", "anonymous", "named")
CONTEXT = ("anonymous", "named")


def neighborhoods(g):
    sizes, links = structure(g)
    rows = {p: [None] * n for p, n in sizes.items()}
    for a, b, flag in links:
        for (p, j), (q, _) in ((a, b), (b, a)):
            if rows[p][j] is not None:
                raise ValueError("Reused edge")
            rows[p][j] = (q, flag)

    def key(p, i):
        order = {p: 0}
        return tuple(
            None
            if v is None
            else (order.setdefault(v[0], len(order)), sizes[v[0]], v[1])
            for v in rows[p][i:] + rows[p][:i]
        )

    return [(key(*a), key(*b)) for a, b, _ in links]


def contexts(g, slots):
    names = {p["name"]: s for p, s in zip(g["panels"], slots, strict=True)}
    if len(set(names.values())) != len(slots):
        raise ValueError("Repeated slot")
    for (a, b, _), local in zip(g["stitches"], neighborhoods(g), strict=True):
        pair = names[a[0]], names[b[0]]
        yield [(local, (local, pair)), (local[::-1], (local[::-1], pair[::-1]))]


def observe(g):
    names = [p["name"] for p in g["panels"]]
    expand({k: v for k, v in g.items() if k != "relations"}, g["relations"])
    values = {}
    for directed, op in zip(contexts(g, names), g["relations"], strict=True):
        for side, both in enumerate(directed):
            amount = op[2] if op and op[0] == "ease" and op[1] == side else 0.0
            for tag, k in zip(CONTEXT, both, strict=True):
                key = (tag, k)
                values[key] = min(values.get(key, amount), amount)
    return values


def lower(values):
    n = len(values)
    return (n, sum(v > 0 for v in values), sorted(values)[n // 20] if n >= 20 else 0.0)


def fit(paired, n):
    bank = defaultdict(list)
    for _, _, g in base.rows(paired, "program", 0, n):
        for key, v in observe(g).items():
            bank[key].append(v)
    return {key: lower(v) for key, v in bank.items()}


def build(g, slots, codes, table):
    orig = codes["mode"]
    pred = codes["program"]
    for r in (orig, pred):
        expand(g, r)
    lists = {m: list(pred if m == "program" else orig) for m in METHODS}
    support = {}
    for i, (a, b, ctx) in enumerate(zip(orig, pred, contexts(g, slots), strict=True)):
        if a or not b or b[0] != "ease":
            continue
        counts = {
            t: table.get((t, k), (0, 0, 0.0))
            for t, k in zip(CONTEXT, ctx[b[1]], strict=True)
        }
        support[str(i)] = counts
        lists["open"][i] = b
        if counts["anonymous"][2] > 0:
            lists["direction"][i] = b
        for t in CONTEXT:
            bound = counts[t][2]
            if bound > 0:
                lists[t][i] = [b[0], b[1], min(b[2], bound)]
    for v in lists.values():
        expand(g, v)
    return lists, support


def protocol(paired):
    path = paired / "program.train.jsonl"
    if digest(path) != read(paired / "paired.json")["train"]["program"]["sha256"]:
        raise ValueError("Training changed")
    return {
        "source": source.protocol(paired),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "training": digest(path),
        "reader": digest(Path(base.__file__)),
    }


def predict(src, i, table):
    inputs, files = src
    _, codes, items = source.old.layout.load(inputs, i)
    layout = items["partners"]
    entry = checked(*files, i)["entry"]
    g = entry["drawing"]["geometry"]
    if entry["rules"] != codes or structure(g) != source.old.draw.shape(
        layout["actions"]
    ):
        raise ValueError("Unpaired graph")
    rules, support = build(g, layout["slots"], codes, table)
    return {
        "rank": i,
        "input": files[1][f"case_{i:03d}.json"],
        "rules": rules,
        "support": support,
    }


def run(root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    src = source.sources(root, paired)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired)
    if first:
        record_json(out / "protocol.json", stamp)
        small = fit(paired, 128)
        predict(src, 1, small)
        print("128 training rows checked", flush=True)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol mismatch")
    if published:
        base.check(out, "all")
    table = fit(paired, 10000)
    part = "first" if first else "all"
    saved = {}
    for i in PILOT if first else range(1, 501):
        path = out / f"case_{i:03d}.json"
        obj = json.loads(
            compact({**predict(src, i, table), "source": digest(out / "protocol.json")})
        )
        if published or (not first and i in PILOT):
            if read(path) != obj:
                raise ValueError("Prediction drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        if i % 100 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, saved)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
