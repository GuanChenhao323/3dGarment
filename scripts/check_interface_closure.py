"""Query strict and re-indexed training combinations without model or feature access."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_sewn_order import levels
from boundary_bundles import compile_actions
from check_plan_evidence import render
from check_slot_incidence import graph, isomorphic, signature_key, trace
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_interface_swaps import FIT, side

TIERS = ("sampled", "strict", "menu", "new")


def join(key, x, y):
    a = side(key[0])
    if a == side(key[1]):
        raise ValueError("Expected a crossing")
    # a indexes the upper endpoint within this ordered panel pair.
    top = sorted((t[2], t[a]) for t in x)
    bottom = sorted((t[2], t[1 - a]) for t in y)
    pairs = []
    for (f, u), (g, v) in zip(top, bottom, strict=True):
        if f != g:
            raise ValueError("Different operation directions")
        pairs.append((v, u, f) if a else (u, v, f))
    return tuple(sorted(pairs))


def prepare(keys, vocab, y):
    base = np.cumsum([0] + list(map(len, vocab)))[:-1]
    parts = defaultdict(lambda: [{}, {}])
    split = [side(k[0]) if side(k[0]) == side(k[-1]) else 2 for k in keys]
    single = 0
    for i, r in enumerate(y):
        labels = r - base
        halves = [{}, {}]
        cross = {}
        for j in np.flatnonzero(labels):
            j = int(j)
            (cross if split[j] == 2 else halves[split[j]])[j] = int(labels[j])
        if not all(any(len(keys[j]) == 1 for j in h) for h in halves):
            single += 1
            continue
        group = tuple(
            (j, tuple(sorted(t[2] for t in vocab[j][v]))) for j, v in cross.items()
        )
        for s, h in enumerate(halves):
            degrees = {
                keys[j][0]: sum(vocab[j][v]) for j, v in h.items() if len(keys[j]) == 1
            }
            key = (tuple(h.items()), tuple(cross.items()))
            parts[group][s].setdefault(
                key, (i, h, cross, tuple(sorted(degrees.values())))
            )
    return parts, single


def joins(keys, vocab, parts, wanted, single):
    # The stitched mask gives every incident degree including self-stitches twice.
    cache = {}
    strict = 0
    for left, right in parts.values():
        for i, up, x, d in left.values():
            for j, down, y, e in right.values():
                same = x == y
                strict += int(same)
                sig = tuple(sorted(d + e))
                if sig not in wanted:
                    continue
                labels = up | down
                joined = {}
                tier = 1
                if same:
                    labels.update(x)
                else:
                    tier = 2
                    for k, v in x.items():
                        tag = (k, v, y[k])
                        if tag not in cache:
                            z = join(keys[k], vocab[k][v], vocab[k][y[k]])
                            cache[tag] = (z, z in vocab[k])
                        z, seen = cache[tag]
                        if not seen:
                            tier = 3
                        joined[keys[k]] = z
                chosen = {keys[k]: vocab[k][v] for k, v in labels.items()} | joined
                graph_key = tuple(
                    sorted((k, len(v) if len(k) == 2 else 1) for k, v in chosen.items())
                )
                try:
                    acts = compile_actions(chosen)
                except ValueError as err:
                    if str(err) not in ("Too many actions", "Too many open seams"):
                        raise
                    continue
                yield sig, tier, graph_key, acts, (i, j)
    if strict + single != 20349:
        raise ValueError("Different label closure")


def solve(keys, vocab, train, queries):
    parts, single = prepare(keys, vocab, train)
    wanted = defaultdict(list)
    answers = {}
    for rank, t in queries.items():
        wanted[signature_key(t)].append((rank, t, graph(t)))
    seen = {}
    for sig, tier, key, acts, ids in joins(keys, vocab, parts, wanted, single):
        if seen.get(key, 4) <= tier:
            continue
        seen[key] = tier
        data = trace(acts)
        if signature_key(data) != sig:
            raise ValueError("Mask degree drift")
        g = graph(data)
        for rank, target, h in wanted[sig]:
            if rank in answers and answers[rank]["level"] <= tier:
                continue
            if isomorphic(g, h):
                if not levels(data, target)["incidence"]:
                    raise ValueError("Invalid witness")
                answers[rank] = {"level": tier, "sources": list(ids), "actions": acts}
    return answers


def table(rows):
    novel = [r for r in rows if r["novel"]]
    if len(rows) != 500 or len(novel) != 42:
        raise ValueError("Wrong cohort")
    counts = [sum(r["level"] <= i for r in novel) for i in range(4)]
    return [
        {
            "tier": k,
            "n": 42,
            "reachable": c,
            "added": c - (counts[i - 1] if i else 0),
            "vertical_hits": sum(r["hit"] for r in novel if r["level"] <= i),
        }
        for i, (k, c) in enumerate(zip(TIERS, counts, strict=True))
    ]


def run(root, paired, refs, first, published):
    private(root)
    src = root / "swap_checked"
    out = root / "swap_closure"
    p, idx = inputs(src, "all", "grade_interface_swaps")
    fit = root / "swap_fit/all"
    spec = root / "quadrant_fit/all/done.json"
    info = read(fit / "done.json")["support"]
    if not (
        digest(spec) == FIT
        and digest(fit / "support.npz") == info["archive"]
        and p["refs"] == digest(refs)
        and p["pred"] == digest(root / "swap_plans/all/done.json")
        and read(root / "swap_plans/protocol.json")["fit"] == digest(fit / "done.json")
        and read(root / "swap_plans/protocol.json")["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Changed inputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **p["helpers"],
            **signature(("grade_interface_swaps", "audit_sewn_order")),
        },
        "plan": digest(Path("docs/interface-closure.md")),
        "previous": digest(src / "all/done.json"),
    }
    truth = cohort(paired, refs)
    rows = []
    queries = {}
    for i in PILOT if first else range(1, 501):
        prev = checked(src, idx, i)
        novel = "novel" in prev["tags"]
        if novel:
            queries[i] = structure(json.loads(truth[i - 1]["geometry_text"]))
        rows.append(
            {
                "rank": i,
                "input": idx[f"case_{i:03d}.json"],
                "novel": novel,
                "sampled": "novel_added" in prev["tags"],
                "hit": prev["scores"]["vertical"]["incidence"],
            }
        )
    m = read(spec)
    with np.load(fit / "support.npz", allow_pickle=False) as z:
        train = z["labels"][: info["train"]]
    vocab = [
        [tuple(v) if len(k) == 1 else tuple(map(tuple, v)) for v in options]
        for k, options in zip(m["keys"], m["vocab"], strict=True)
    ]
    answers = solve(list(map(tuple, m["keys"])), vocab, train, queries)
    for r in rows:
        r.update(answers.get(r["rank"], {"level": 4}))
        if r["sampled"]:
            if r["level"] != 1:
                raise ValueError("Lost a sampled graph")
            r["level"] = 0
    t = {} if first else {"swap_closure.csv": table(rows)}
    if published:
        old, files = inputs(out, "all", Path(__file__).stem)
        if (
            old != meta
            or any(
                checked(out, files, r["rank"])
                != {**r, "source": digest(out / "protocol.json")}
                for r in rows
            )
            or any(
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
                for k, v in t.items()
            )
        ):
            raise ValueError("Changed closure")
        print("Verified closure and witnesses")
        return
    seal(out, meta, rows, first, t)
    print("queries", len(queries))
    for v in t.values():
        print(render(v).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
