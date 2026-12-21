"""Open missing local stitch counts without proposing new panel rosters."""

import argparse
from itertools import combinations
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import replay_contact_selection as stable
from sewable.gen.stitch_program import compact

s = stable.s
prior = s.stage
graphs = s.graphs
x = s.x
STUDY = "substitute_contacts"
SPEC = Path("docs/contact-substitutions.md")
METHODS = ("pair", "joint", "shift")
KEEP = 32


def classes(paired, n):
    _, links, _, counts = x.training(paired, n)
    return {k: sorted({0, *map(int, v)}) for k, v in zip(links, counts.T, strict=True)}


def changes(obj, options, votes):
    panels, c = x.unpack(obj)
    moves = []
    for k, vs in options.items():
        if not set(k) <= panels:
            continue
        seen = graphs.allowed(votes, *k)
        moves.extend((k, v, v not in seen) for v in vs if v != c[k])

    def apply(*steps):
        z = c.copy()
        for k, v, _ in steps:
            if v:
                z[k] = v
            elif k in z:
                del z[k]
        if z:
            yield x.pack(panels, z)

    for move in moves:
        if move[2]:
            yield from apply(move)
    for a, b in combinations(moves, 2):
        if (a[2] or b[2]) and a[0] != b[0] and not set(a[0]).isdisjoint(b[0]):
            yield from apply(a, b)


def evaluate(obj, fit, i):
    # Match the canonical scores even in cases of numerical ties.
    def readout(j):
        a, _, b = stable.score(obj, fit, j)
        return round(a * 10**12), round(b * 10**12)

    a, b = readout(i)
    u, v = readout((i + 1) % fit[1].shape[1])
    return a, a + b, u + v


def predict(original, star, options, fit, i):
    _, votes = graphs.fields(original)
    pool = {}
    for g in original:
        for obj in changes(g, options, votes):
            pool[compact(obj)] = obj
    if set(pool).intersection(map(compact, star)):
        raise ValueError("Existing count support")
    costs = {k: evaluate(obj, fit, i) for k, obj in pool.items()}
    limit = graphs.BUDGET - min(KEEP, len(star))
    orders = {
        m: sorted(pool, key=lambda k, j=j: (-costs[k][j], k))[:limit]
        for j, m in enumerate(METHODS)
    }
    keys = sorted(set().union(*orders.values()))
    index = {k: j for j, k in enumerate(keys)}
    return {
        "graphs": [pool[k] for k in keys],
        "costs": [list(costs[k]) for k in keys],
        "ranking": {m: [index[k] for k in order] for m, order in orders.items()},
        "available": len(pool),
    }


def pools(row, old):
    base = list(old)
    outputs = {"star": base}
    count = min(row["available"], graphs.BUDGET - min(KEEP, len(base)))
    for j, m in enumerate(METHODS):
        idx = row["ranking"][m]
        if (
            len(idx) != count
            or len(set(idx)) != count
            or any(not 0 <= k < len(row["graphs"]) for k in idx)
        ):
            raise ValueError("Invalid budget")
        if (
            idx
            != sorted(
                range(len(row["graphs"])),
                key=lambda k, j=j: (-row["costs"][k][j], compact(row["graphs"][k])),
            )[:count]
        ):
            raise ValueError("Rank drift")
        added = [row["graphs"][k] for k in idx]
        values = base[:KEEP] + added + base[KEEP : graphs.BUDGET - count]
        if len(values) != min(graphs.BUDGET, len(base) + count) or len(
            {compact(v) for v in values}
        ) != len(values):
            raise ValueError("Invalid pool")
        outputs[m] = values
        outputs[m + "_first"] = added[:1]
    return outputs


def protocol(paired, features):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "base": stable.protocol(paired, features),
        "ranking": prior.DRAW,
        "builder": digest(Path(prior.__file__)),
    }


def run(features, root, paired, tower, cells, published):
    private(root)
    a = graphs.verify(root / s.model.STUDY, prior.DRAW)
    b = graphs.verify(root / graphs.STUDY, s.model.prior.DRAW)
    for src, stamp in ((a, s.model.protocol(paired)), (b, graphs.protocol(paired))):
        if read(src[0] / "protocol.json") != stamp:
            raise ValueError("Source drift")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, features)
    for n in [10000] if published else [128, 10000]:
        opts = classes(paired, n)
        fit = s.fit(features, paired, tower, cells, n)
        if n == 128:
            new, old = checked(*a, 1), checked(*b, 1)
            star = prior.choices(new, old)["star"]
            pools(predict(old["original"], star, opts, fit, 0), star)
            record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if published:
            s.base.check(out, part)
        if part == "all":
            s.base.check(out, "first")
        files = {}
        for i in ids:
            new, old = checked(*a, i), checked(*b, i)
            key = f"case_{i:03d}.json"
            if new["input"] != b[1][key]:
                raise ValueError("Input drift")
            star = prior.choices(new, old)["star"]
            obj = {
                "rank": i,
                "input": [a[1][key], b[1][key]],
                "source": digest(out / "protocol.json"),
                **predict(old["original"], star, opts, fit, i - 1),
            }
            pools(obj, star)
            if published or (part == "all" and i in PILOT):
                if read(out / key) != obj:
                    raise ValueError("Prediction drift")
            else:
                record_json(out / key, obj)
            files[key] = digest(out / key)
            if i % 50 == 0:
                print(i, flush=True)
        if not published:
            finish(out, part, files)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
