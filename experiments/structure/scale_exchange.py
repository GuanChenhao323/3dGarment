"""Minimum bundle edits and a conditional image exchange on sealed predictions."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read

from experiments.structure import grade_scale_sets as base

pred, axis, store = base.pred, base.axis, base.store
STUDY = "scale_exchange"
SPEC = Path("docs/scale-exchange.md")
PLANS = "7e3983be9e19a0ef92fba8ee2813a60d513adb996c44a3115f6864803451ab43"
HISTORY = "4248ab06e62416e6813b0b8b76a398985b95c2badb3aa1b1954e999c43728a91"
ARCHIVES = {pred.pred.STUDY: pred.parent.PLANS, pred.STUDY: PLANS, base.STUDY: HISTORY}
ALL = (1 << 32) - 1


def permutations(matrix):
    """Histogram of diagonal sums over all permutations of the columns."""
    n = len(matrix)
    if not 1 <= n <= 16 or any(len(r) != n or set(r) - {0, 1} for r in matrix):
        raise ValueError("Invalid exchange block")
    layer = {0: Counter({0: 1})}
    for row in matrix:
        nxt = defaultdict(Counter)
        for used, counts in layer.items():
            for j, v in enumerate(row):
                if not used & (1 << j):
                    dest = nxt[used | (1 << j)]
                    for k, c in counts.items():
                        dest[k + v] += c
        layer = nxt
    dist = layer[(1 << n) - 1]
    if sum(dist.values()) != math.factorial(n):
        raise ValueError("Lost assignments")
    return dist


def distribution(blocks):
    total = Counter({0: 1})
    for matrix in blocks:
        p = permutations(matrix)
        new = Counter()
        for i, a in total.items():
            for j, b in p.items():
                new[i + j] += a * b
        total = new
    return total


def minimum(options, allowed):
    """Each component pair has a list of possible joint acceptance masks."""
    if len(options) != len(options[0]):
        raise ValueError("Different numbers of components")
    inf = len(allowed) + 1
    cost = np.full((len(options), len(options)), inf, dtype=np.int64)
    for i, row in enumerate(options):
        for j, roots in enumerate(row):
            for root in roots:
                cost[i, j] = min(
                    cost[i, j], sum(not (allowed[k] & mask) for k, mask in root)
                )
    z = int(cost[axis.linear_sum_assignment(cost)].sum())
    return z if z < inf else -1


def roots(a, b, groups, indices, bank, grids):
    if len(a) != len(b):
        return []
    u = min(a, key=lambda x: sum(y[2] == a[x][2] for y in a.values()))
    local = [g for g in groups.values() if g[0][0] in a]
    output = set()
    for v in b:
        if b[v][2] != a[u][2]:
            continue
        mapping = axis.rooted(a, b, u, v)
        if mapping is None:
            continue
        masks = []
        for links in local:
            h, j = links[0][1:3]
            types, logs, _ = bank[h][j]
            changing, grid = grids.get((h, j), (set(), [None]))

            def accepts(
                point,
                types=types,
                changing=changing,
                logs=logs,
                mapping=mapping,
                links=links,
            ):
                return all(
                    base.accepted(
                        pred.code(types[t], point if t in changing else logs[t]),
                        b[mapping[x]][3],
                    )
                    for x, _, _, t in links
                )

            mask = sum(1 << k for k, point in enumerate(grid) if accepts(point))
            if not mask:
                break
            if changing:
                masks.append((indices[h, j], mask))
        else:
            output.add(tuple(sorted(masks)))
    return sorted(output)


def build(plan, aligned, allocated, bank, grids, ref):
    data = axis.shape(plan["actions"])
    src = axis.rings(axis.annotated(data, ops=aligned), True)
    target = axis.rings(
        axis.annotated(
            axis.structure(json.loads(ref["geometry_text"])),
            truth=axis.expected(*axis.reference(ref)),
        ),
        True,
    )
    slots, active = allocated
    groups = defaultdict(list)
    for (x, _, _), (h, j, t) in zip(data[1], slots, strict=True):
        groups[h, j].append((x, h, j, t))
    if any(
        sum(g[0][0] in c for c in src) != 1
        or not any(all(x in c for x, _, _, _ in g) for c in src)
        for g in groups.values()
    ):
        raise ValueError("Bundle spans components")
    indices = {k: i for i, k in enumerate(active)}
    return [[roots(a, b, groups, indices, bank, grids) for b in target] for a in src]


def exchange_groups(root, m, grids):
    files = {
        k: store.old.bind(root / k, ARCHIVES[k]) for k in (pred.pred.STUDY, pred.STUDY)
    }
    groups = defaultdict(dict)
    identity = {}
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        b, row = [store.old.checked(root / k, v[name], i) for k, v in files.items()]
        if row["input"][pred.pred.STUDY] != files[pred.pred.STUDY][name]:
            raise ValueError("Stale plan")
        plan = b["plans"]["joint"]
        aligned = row["outputs"]["median"]
        key = (tuple(plan["picks"]), json.dumps(aligned))
        invariant = (
            pred.allocate(plan, aligned, m, grids),
            row["choices"]["frequency"],
            row["choices"]["layout"],
        )
        if identity.setdefault(key, invariant) != invariant:
            raise ValueError("Nonvisual input or control drift")
        groups[key][i] = row["choices"]["joint"]
    if len(groups) != 382 or sum(len(g) > 1 for g in groups.values()) != 47:
        raise ValueError("Changing blocks")
    return {i: g for g in groups.values() for i in g}


def analyze(m, grids, ref, peers, items, sig, i):
    b, row, grade = items
    if (
        grade["input"][pred.STUDY] != sig[pred.STUDY]
        or grade["input"][pred.pred.STUDY] != sig[pred.pred.STUDY]
    ):
        raise ValueError("Different parent scores")
    plan = b["plans"]["joint"]
    aligned = row["outputs"]["median"]
    alloc = pred.allocate(plan, aligned, m, grids)
    active = alloc[1]
    family = []
    for h, j in active:
        labels = {
            pred.code(m["bank"][h][j][0][t], grids[h, j][1][0])[0]
            for t in grids[h, j][0]
        }
        family.append(next(iter(labels)) if len(labels) == 1 else "mixed")
    choices = row["choices"]

    def bits(values):
        if len(values) != len(active) or any(not 0 <= v < 32 for v in values):
            raise ValueError("Invalid scale vector")
        return [1 << v for v in values]

    masks = {k: bits(choices[k]) for k in base.ARMS}
    feasible = grade["grid"]
    options = (
        build(plan, aligned, alloc, m["bank"], grids, ref) if grade["donor"] else None
    )

    def cost(allowed):
        return minimum(options, allowed) if options is not None else -1

    distances = {k: cost(v) for k, v in masks.items()}
    for k, d in distances.items():
        if (d == 0) != bool(grade["scores"][k]["full"]) or (d >= 0) != bool(feasible):
            raise ValueError("Inconsistent reach")
    joint = masks["joint"]
    pooled = [sum(set(col)) for col in zip(*masks.values(), strict=True)]
    changed = {
        k: int(
            cost([ALL if t == k else a for t, a in zip(family, joint, strict=True)])
            == 0
        )
        for k in ("ease", "gather")
    }
    exchanges = [int(cost(bits(other)) == 0) for other in peers.values()]
    if exchanges[list(peers).index(i)] != int(distances["joint"] == 0):
        raise ValueError("Bad diagonal")
    return {
        "members": list(peers),
        "exchange": exchanges,
        "arms": distances,
        "any": int(0 in distances.values()),
        "pool": int(cost(pooled) == 0),
        "grid": feasible,
        "type": changed,
        "mixed": family.count("mixed"),
        "variables": len(active),
        "distinct": len(set(map(tuple, peers.values()))),
    }


def tables(rows):
    group = defaultdict(list)
    for r in rows:
        group[tuple(r["members"])].append(r)
    blocks = []
    for key, sub in group.items():
        if key != tuple(r["rank"] for r in sub):
            raise ValueError("Misordered peers")
        blocks.append([r["exchange"] for r in sub])
    d = distribution(blocks)
    total = sum(d.values())
    observed = sum(sum(a[i][i] for i in range(len(a))) for a in blocks)
    mean = sum(k * v for k, v in d.items())
    tail = sum(v for k, v in d.items() if k >= observed)
    if observed != 124:
        raise ValueError("Wrong diagonal")
    out = []
    for key in ("all", "repeated", "distinct", "unique"):
        sub = [
            r
            for r in rows
            if {
                "all": True,
                "repeated": len(r["members"]) > 1,
                "unique": len(r["members"]) == 1,
                "distinct": r["distinct"] > 1,
            }[key]
        ]
        miss = [r for r in sub if r["arms"]["joint"] > 0]
        hits = [r for r in sub if r["arms"]["joint"] == 0]
        win = sum(sum(r["exchange"]) for r in miss)
        lose = sum(len(r["members"]) - sum(r["exchange"]) for r in hits)
        out.append(
            {
                "group": key,
                "n": len(sub),
                "blocks": len({tuple(r["members"]) for r in sub}),
                "variable": sum(r["variables"] > 0 for r in sub),
                "grid": sum(r["grid"] for r in sub),
                "joint": len(hits),
                "miss": len(miss),
                "other": sum(len(r["members"]) - 1 for r in sub),
                "gain": win,
                "loss": lose,
                "rescued": sum(any(r["exchange"]) for r in miss),
                "broken": sum(not all(r["exchange"]) for r in hits),
                "any": sum(r["any"] for r in miss),
                "pool": sum(r["pool"] for r in miss),
                "ease": sum(r["type"]["ease"] for r in miss),
                "gather": sum(r["type"]["gather"] for r in miss),
                "both": sum(all(r["type"].values()) for r in miss),
                "mixed": sum(r["mixed"] for r in sub),
            }
        )
    edit = []
    for arm in base.ARMS:
        c = Counter(r["arms"][arm] for r in rows)
        for k in range(-1, max(c) + 1):
            edit.append({"arm": arm, "edits": k, "n": c[k]})
    if out[0]["miss"] != 78 or out[1]["miss"] != 32:
        raise ValueError("Feasible misses drift")
    gate = {
        "observed": observed,
        "mean_million": round(mean * 10**6 / total),
        "lo": min(d),
        "hi": max(d),
        "tail_million": round(tail * 10**6 / total),
        "visual": int((observed - 3) * total >= mean and 20 * tail <= total),
        **{k: int(out[0][k] >= 39) for k in ("pool", "ease", "gather")},
    }
    return {
        "scale_exchange.csv": out,
        "scale_edits.csv": edit,
        "scale_permutation.csv": [{"success": k, "count": d[k]} for k in sorted(d)],
        "scale_exchange_gate.csv": [gate],
    }


def run(root, paired, refs, data, full, published):
    cfg, m = base.old.p.check(root, paired, refs)
    meta = read(root / base.STUDY / "protocol.json")
    if (
        meta["paired"] != cfg["paired"]
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(base.__file__))
        or meta["archives"][pred.STUDY] != PLANS
    ):
        raise ValueError("S363 grading drift")
    grids = pred.fit.law.catalog(root, data, cfg, m)
    peers = exchange_groups(root, m, grids)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "parent": digest(root / base.STUDY / "protocol.json"),
        "archives": ARCHIVES,
        "modules": [
            digest(Path(v.__file__)) for v in (pred, axis, store, pred.fit.law)
        ],
        "helpers": pred.gen.signature(
            (
                "audit_ordered_instructions",
                "audit_ordered_bundles",
                "score_stitch_program",
                "predict_bundle_axis",
                "score_rule_recovery",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: analyze(m, grids, pop[i - 1], peers[i], items, sig, i),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
