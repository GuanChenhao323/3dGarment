"""Borrow evidence from different directed seams without sharing their amounts."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import addresses, groups, load_fit, observations, protocol
from grade_amount_margin import LOCK, READERS
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest, read
from project_stitch_addresses import ARMS, answers
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

PLAN = Path("docs/conditional-stitch-lengths.md")


def owners(data, root):
    if protocol(data) != read(root / "fit/protocol.json"):
        raise ValueError("Wrong training source")
    rows = iter(read(root / "fit/all/bank.json"))
    ids = defaultdict(list)
    seen = set()
    n = 0
    for i, row in enumerate(records(data / "program.train.jsonl")):
        if row["split"] != "train" or row["design_id"] in seen:
            raise ValueError("Design leakage or duplicate")
        seen.add(row["design_id"])
        obj = json.loads(target_of(row))
        for entry in observations(obj):
            if compact(next(rows)) != compact(entry):
                raise ValueError("Wrong training row")
            n += 1
            for key in groups(*entry[:3]):
                if key[0] < 2:
                    seq = ids[key]
                    if seq and seq[-1] >= i:
                        raise ValueError("Repeated named address")
                    seq.append(i)
    if len(seen) != 10000 or n != 77669 or next(rows, None) is not None:
        raise ValueError("Missing training examples")
    return {k: np.asarray(v, dtype=np.int32) for k, v in ids.items()}


def align(a, b, ids):
    _, i, j = np.intersect1d(ids[a], ids[b], assume_unique=True, return_indices=True)
    if len(i) < 32:
        return None
    seed = int.from_bytes(
        hashlib.sha256(compact([1212, a, b]).encode()).digest()[:8], "big"
    )
    return i, j, np.random.default_rng(seed).permutation(len(i))


def evidence(index, items, ids, cache):
    key, log = items[index]
    effect = np.zeros((2, len(log)))
    n = 0
    if key in ids:
        for i, (other, z) in enumerate(items):
            if i == index or other not in ids:
                continue
            if key == other:
                raise ValueError("Repeated target")
            if (key, other) not in cache:
                cache[key, other] = align(key, other, ids)
            match = cache[key, other]
            if match is None:
                continue
            a, b, perm = match
            w = np.maximum(z[b], -4.5)
            w = w - w.mean()
            effect[0, a] += w
            effect[1, a] += w[perm]
            n += 1
    return n, effect / max(n, 1)


def predict(obj, p, ops, bank, ids, cache):
    sites = {
        pair(a, b): (a, spec)
        for (a, b, _), spec in zip(obj["stitches"], addresses(obj), strict=True)
    }
    items = []
    indexes = []
    for j, op in enumerate(ops):
        kind, a, b = op[:3]
        start, spec = sites.pop(pair(a, b))
        if kind == "seam_equal":
            continue
        side = int(tuple(start) != tuple(a))
        d, r = [p.edge(tuple(u)).length() for u in (a, b)]
        _, (_, top) = bank.select(spec, kind, side, d, r)
        key = next(h for h in groups(spec, kind, side) if h in bank.groups)
        pool = bank.cache[key]
        if top != op[3] or (key[0] < 2 and len(ids[key]) != len(pool.d)):
            raise ValueError("Changed observation pool")
        log = -0.5 * (
            ((pool.d - d) / (10 + 0.03 * d)) ** 2
            + ((pool.r - r) / (10 + 0.03 * r)) ** 2
        )
        items.append((key, log))
        indexes.append(j)
    if sites:
        raise ValueError("Incomplete operation output")
    results = {"contour": ops, "conditional": ops.copy(), "shuffle": ops.copy()}
    flags = []
    for i, (key, log) in enumerate(items):
        n, e = evidence(i, items, ids, cache)
        j = indexes[i]
        flags.append([j, key[0], n, int(np.max(np.abs(e[0])) > 1e-12)])
        if n:
            for k, extra in zip(("conditional", "shuffle"), e, strict=True):
                score = log + extra
                t = bank.cache[key].best(np.exp(score - score.max()))
                results[k][j] = [*ops[j][:3], t]
    return {**results, "flags": flags}


def run(val, root, replay):
    data = val.parent / "paired"
    cases, texts, seal = answers(data, val, False)
    src = root / "amount_margin_draw"
    meta, ix = inputs(src, "all", "estimate_amount_margin")
    if (
        seal != DEVELOPMENT
        or len(cases) != 500
        or digest(src / "all/done.json") != LOCK
        or digest(root / "fit/all/done.json") != meta["bank"]
    ):
        raise ValueError("Changed development inputs")
    bank = load_fit(root)
    ids = owners(data, root)
    print("groups", len(ids), flush=True)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "sources": [LOCK, meta["bank"]],
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "estimate_amount_margin",
                    "grade_amount_margin",
                    "audit_stitch_novelty",
                    "fit_stitch_address_table",
                )
            ),
        },
    }
    cache = {}

    def one(i, name):
        old = checked(src, ix, i)
        r = {"input": ix[name], "drawing": old["input"][0]}
        for arm in ARMS:
            base = old[arm]
            if base["rejected"]:
                r[arm] = {"rejected": True}
                continue
            obj = json.loads(texts[arm][i - 1])
            obj.pop("relations", None)
            p = parse_output(compact(obj), "geometry")[0]
            r[arm] = {
                "rejected": False,
                **{
                    k: predict(obj, p, base[k]["contour"], bank, ids, cache)
                    for k in READERS
                },
            }
        return r

    out = root / "conditional_stitch_draw"
    if replay:
        s, index = inputs(out, "all", Path(__file__).stem)
        if stamp != s:
            raise ValueError("Different settings")
        for i in range(1, 501):
            if checked(out, index, i) != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **one(i, f"case_{i:03d}.json"),
            }:
                raise ValueError("Prediction changed")
    else:
        archive(out, stamp, True, one)
        print(digest(out / "first/done.json"), flush=True)
        cache.clear()
        archive(out, stamp, False, one)
    print(digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
