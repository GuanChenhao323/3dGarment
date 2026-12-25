"""Amount ordering at matched generated addresses and exact calibration ceilings."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.structure import donor_transition as prev

old = prev.old
model = prev.model
cross = prev.cross
src = prev.base.ce.src
STUDY = "amount_order_test"
SPEC = Path("docs/amount-order-test.md")
ARCHIVES = {
    m.STUDY: prev.ARCHIVES[m.STUDY] for m in (prev.grade, src, prev.base.ce, cross)
}


def interval(r, y):
    r, y = Fraction(r), Fraction(y)
    if r <= 0 or y < 0:
        raise ValueError("Invalid target")
    lo, hi = Fraction(11, 10), Fraction(3)
    return (max(lo, r - 3 * r / y), min(hi, r + 3 * r / y)) if y else (lo, hi)


def curve(requests, ordered=True):
    groups = defaultdict(list)
    for k, lo, hi in requests:
        groups[k].append((lo, hi))
    values = {}
    x = Fraction(11, 10)
    for k, limits in sorted(groups.items()):
        a = max(t[0] for t in limits)
        x = max(x, a) if ordered else a
        if x > min(t[1] for t in limits):
            return None
        values[k] = x
    return values


def best_compatible(bank):
    # Greedy coloring provides a valid upper bound on each remaining prefix.
    ids = [i for i, s in bank.items() if curve(s) is not None]
    edges = [0] * len(ids)
    for i, j in combinations(range(len(ids)), 2):
        if curve(bank[ids[i]] + bank[ids[j]]) is not None:
            edges[i] |= 1 << j
            edges[j] |= 1 << i
    best = []

    def extend(nodes, candidates):
        nonlocal best
        if len(nodes) > len(best):
            best = nodes
        order = []
        color = 0
        left = candidates
        while left:
            color += 1
            avail = left
            while avail:
                bit = avail & -avail
                j = bit.bit_length() - 1
                order.append((j, color))
                left ^= bit
                avail &= ~(edges[j] | bit)
        for j, bound in reversed(order):
            if len(nodes) + bound <= len(best):
                return
            extend([*nodes, ids[j]], candidates & edges[j])
            candidates ^= 1 << j

    extend([], (1 << len(ids)) - 1)
    values = curve([r for i in best for r in bank[i]])
    if values is None:
        raise ValueError("Inconsistent clique")
    # Extend a witness to all bins, verifying each complete design independently.
    x = Fraction(11, 10)
    for k in range(src.K):
        x = values.setdefault(k, x)
    if set(best) != {
        i for i, s in bank.items() if all(lo <= values[k] <= hi for k, lo, hi in s)
    }:
        raise ValueError("Wrong witness")
    return best, values


def read(items, sig):
    grade, p, learned, mask = items
    if (
        grade["input"][3:] != sig[1:]
        or learned["input"] != sig[1]
        or mask["input"][1] != sig[1]
        or grade["rank"] not in mask["sources"]
        or grade["key"] != mask["sources"][0]
        or grade["order"] != int(mask["target"] is not None)
        or grade["separated"] != mask["separated"]
    ):
        raise ValueError("Wrong input")
    commands, _ = prev.predict(p, learned)
    for k, a in zip(prev.ARMS, ("oo", "cc"), strict=True):
        if cross.recover(mask["target"], commands[a]) != grade["scores"][k]:
            raise ValueError("Changed role or amount")
    gather = []
    for j, d, r, y in mask["target"] or []:
        b = p["median"][j][d]
        if not 0 <= b < src.K or not isinstance(b, int):
            raise ValueError("Wrong bin")
        gather.append([j, d, r, y, b])
    return {
        "group": mask["sources"],
        "ordered": grade["order"],
        "separated": grade["separated"],
        "gather": gather,
        "scores": {k: grade["scores"][k] for k in prev.ARMS},
    }


def requests(row):
    return {(j, d): (b, *interval(r, y)) for j, d, r, y, b in row["gather"]}


def concordance(a, b):
    x, u, v = a
    y, s, t = b
    if v < u or t < s:
        raise ValueError("Empty band")
    if u <= t and s <= v:
        return None
    return 1 if x == y else 2 * int((v < s) == (x < y))


def rank_score(rows, mode):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"][0]].append(r)
    values = []
    images = set()
    units = common = win = tie = loss = 0
    for _, g in sorted(groups.items()):
        block = []
        paired = mode == "between"
        for a, b in combinations(g, 2) if paired else ((r, r) for r in g):
            u, v = requests(a), requests(b)
            pairs = (
                [(u[k], v[k]) for k in u.keys() & v.keys()]
                if paired
                else list(combinations(u.values(), 2))
            )
            common += len(pairs)
            scores = [s for x, y in pairs if (s := concordance(x, y)) is not None]
            if not scores:
                continue
            units += 1
            images.update([a["rank"], b["rank"]])
            win += scores.count(2)
            tie += scores.count(1)
            loss += scores.count(0)
            block.append(sum(scores) / (2 * len(scores)))
        if block:
            values.append(np.mean(block))
    n = len(values)
    lo = hi = -1
    if n >= 2:
        bootstrap = (
            np.random.default_rng(1212).choice(values, size=(10000, n)).mean(axis=1)
        )
        lo, hi = [round(1e6 * x) for x in np.quantile(bootstrap, [0.025, 0.975])]
    return {
        "mode": mode,
        "plans": n,
        "images": len(images),
        "units": units,
        "common": common,
        "win": win,
        "tie": tie,
        "loss": loss,
        "score": round(1e6 * np.mean(values)) if n else -1,
        "lo": lo,
        "hi": hi,
    }


def tables(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"][0]].append(r["rank"])
    if (
        len(groups) != 308
        or any(r["group"] != groups[r["group"][0]] for r in rows)
        or sum(r["ordered"] for r in rows) != 301
        or sum(len(r["gather"]) for r in rows) != 1028
    ):
        raise ValueError("Changed support")
    scores = [rank_score(rows, k) for k in ("between", "within")]
    selected = [r for r in rows if r["separated"]]
    bounds = []
    proofs = {}
    for k, n in zip(prev.ARMS, (70, 86), strict=True):
        bank = {
            r["rank"]: list(requests(r).values())
            for r in selected
            if r["scores"][k]["sides"]
        }
        hits = sum(r["scores"][k]["amounts"] for r in selected)
        if (
            len(selected) != 296
            or len(bank) != n
            or hits != 2
            or any(not seq for seq in bank.values())
        ):
            raise ValueError("Different directed set")
        best, mapping = best_compatible(bank)
        proofs[k] = {"best": best, "mapping": [str(mapping[i]) for i in range(src.K)]}
        free = sum(curve(z, False) is not None for z in bank.values())
        mono = sum(curve(z) is not None for z in bank.values())
        if not hits <= len(best) <= mono <= free <= n:
            raise ValueError("Non-nested ceiling")
        bounds.append(
            {
                "reader": k,
                "n": len(selected),
                "directed": n,
                "predicted": hits,
                "shared": len(best),
                "private": mono,
                "ties_only": free,
            }
        )
    rank = scores[0]
    eligible = rank["plans"] >= 10 and rank["lo"] > 500000
    gains = all(r["shared"] >= r["predicted"] + 5 for r in bounds)
    a = bounds[0]
    internal = 2 * (a["directed"] - a["private"]) > a["directed"] - a["predicted"]
    gate = {
        "rank": int(eligible),
        "gain": int(gains),
        "calibrate": int(eligible and gains),
        "internal": int(internal),
    }
    return {
        "amount_order_pairs.csv": scores,
        "amount_order_bounds.csv": bounds,
        "amount_order_gate.csv": [gate],
    }, proofs


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (prev, prev.grade, src, prev.base.ce, cross, model, old)
        ],
        "helpers": model.signature(("train_signed_feed",)),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    rows = []
    for i in range(1, 501):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        if any(r["rank"] != i for r in items):
            raise ValueError("Rank drift")
        rows.append({"rank": i, "input": sig, **read(items, sig)})
        if i == 8:
            model.save(out, "first", rows, published)
    tabs, witness = tables(rows)
    rows[-1]["certificates"] = witness
    model.save(out, "all", rows, published, tabs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
