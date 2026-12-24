"""Condition a whole-command exchange on the exact generated layout."""

import argparse
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.structure import grade_neural_gather_count as grade
from experiments.structure import predict_learned_gather_count as feed
from sewable.gen.stitch_program import compact

old = grade.old
model = grade.model
sep = grade.sep
pred = grade.pred
STUDY = "plan_matched_exchange_checked"
SPEC = Path("docs/plan-matched-exchange.md")
ARCHIVES = {
    "plans": pred.src.ARCHIVES["plans"],
    pred.STUDY: feed.ARCHIVE,
    "draw": pred.src.ARCHIVES["draw"],
    grade.mag.prior.STUDY: grade.mag.ARCHIVES[grade.mag.prior.STUDY],
    sep.STUDY: grade.mag.ARCHIVES[sep.STUDY],
    grade.STUDY: "e14fdf2eb2d98e74c1698569a0d6ea4fccf83fc9819f8efca28dd66c8b82fdc8",
}
METRICS = ("count", "sites", "sides", "amounts")


def distribution(matrix):
    """Count bijections exactly, with repeated predictions still distinct by index."""
    n = len(matrix)
    if any(len(r) != n or any(x not in (0, 1) for x in r) for r in matrix):
        raise ValueError("Binary square matrix required")
    dp = {0: {0: 1}}
    for row in matrix:
        nxt = defaultdict(Counter)
        for mask, hist in dp.items():
            for j, hit in enumerate(row):
                bit = 1 << j
                if not mask & bit:
                    dest = nxt[mask | bit]
                    for k, v in hist.items():
                        dest[k + hit] += v
        dp = nxt
    counts = dp[(1 << n) - 1]
    if sum(counts.values()) != math.factorial(n):
        raise ValueError("Permutation mass")
    return counts


def combine(a, b):
    out = Counter()
    for i, x in a.items():
        for j, y in b.items():
            out[i + j] += x * y
    return out


def exact(blocks):
    law = {0: 1}
    observed = 0
    expected = Fraction()
    for block in blocks:
        observed += sum(r[i] for i, r in enumerate(block))
        expected += Fraction(sum(map(sum, block)), len(block))
        law = combine(law, distribution(block))
    mass = sum(law.values())
    if Fraction(sum(k * v for k, v in law.items()), mass) != expected:
        raise ValueError("Permutation mean")
    tail = sum(v for k, v in law.items() if k >= observed)
    return observed, expected, Fraction(tail, mass), law


def compatible(u, v):
    # Evaluate interval intersection with exact arithmetic on the stored floats.
    for (_, _, r, y), (_, _, s, z) in zip(u, v, strict=True):
        if y and z:
            a, b = Fraction(r), Fraction(s)
            if abs(a - b) > 3 * (a / Fraction(y) + b / Fraction(z)):
                return False
    return True


def largest_box_family(targets):
    """Within one directed mask, pairwise box overlap guarantees common intersection."""
    edges = []
    for i, t in enumerate(targets):
        edges.append(sum(1 << j for j in range(i) if compatible(t, targets[j])))
    best = 0

    def visit(bits, n):
        nonlocal best
        best = max(best, n)
        while bits and n + bits.bit_count() > best:
            i = bits.bit_length() - 1
            bits ^= 1 << i
            visit(bits & edges[i], n + 1)

    visit((1 << len(targets)) - 1, 0)
    return best


def ceiling(values, metric):
    groups = defaultdict(list)
    for t in values:
        if t is None:
            continue
        key = tuple((i, s) for i, s, _, _ in t)
        if metric == "count":
            key = len(key)
        elif metric == "sites":
            key = tuple(i for i, _ in key)
        groups[key].append(t)
    fn = largest_box_family if metric == "amounts" else len
    return max(map(fn, groups.values()), default=0)


def target(obj, m, truth):
    out = []
    for i, (a, b, _) in enumerate(obj["stitches"]):
        u, v = m[tuple(a)], m[tuple(b)]
        kind, donor, r, y = truth[sep.base.pair(u, v)]
        if kind == "gather":
            if donor not in (u, v) or r <= 0 or y < 0 or not math.isfinite(r + y):
                raise ValueError("Invalid gather")
            out.append([i, int(donor == v), r, y])
    return out


def recover(t, codes):
    if t is None:
        return dict.fromkeys(METRICS, 0)
    c = [(i, x[1], x[2]) for i, x in enumerate(codes) if x]
    sites = [a[0] for a in t] == [b[0] for b in c]
    sides = sites and all(a[1] == b[1] for a, b in zip(t, c, strict=True))
    amounts = sides and all(
        abs(r - w) * y / r <= 3 for (_, _, r, y), (_, _, w) in zip(t, c, strict=True)
    )
    return {
        "count": int(len(t) == len(c)),
        "sites": int(sites),
        "sides": int(sides),
        "amounts": int(amounts),
    }


def address_map(loc, ordered):
    if bool(ordered) != ("addresses" in loc):
        raise ValueError("Missing or unexpected addresses")
    return {tuple(a): tuple(b) for a, b in loc.get("addresses", [])}


def evaluate(i, items, sig, ref, candidates):
    raw, loc, g, previous = items
    if (
        previous["input"] != [*sig[2:5], sig[1]]
        or raw["input"] != sig[0]
        or g["input"][0] != sig[3]
        or g["input"][2] != sig[2]
    ):
        raise ValueError("Different sources")
    e = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    obj = e["drawing"]["geometry"]
    if e["rules"] != candidates[i] or g["order"] != previous["order"]:
        raise ValueError("Original decision drift")
    m = address_map(loc, g["order"])
    if bool(m) != bool(g["order"]):
        raise ValueError("Map drift")
    truth = sep.base.expected(*sep.base.reference(ref))
    t = target(obj, m, truth) if m else None
    scores = []
    for j, codes in candidates.items():
        z = recover(t, codes)
        if m and sep.recovery(obj, codes, m, truth) != {k: z[k] for k in METRICS[1:]}:
            raise ValueError("Independent score drift")
        if j == i and any(previous["scores"]["original"][k] != z[k] for k in METRICS):
            raise ValueError("S217 diagonal drift")
        scores.append(z)
    return {
        "rank": i,
        "input": sig,
        "sources": list(candidates),
        "scores": scores,
        "target": t,
        **{k: previous[k] for k in ("order", "separated", "unseen", "novel")},
    }, obj["stitches"]


def summarize(group, groups, metric):
    # Keep all candidate columns even when only some target rows are in a subset.
    n = order = aligned = possible = constant = above = vary = 0
    perm = other = Fraction()
    rep = 0
    deltas = []
    for rows in groups:
        local = 0
        expected = Fraction()
        for r in rows:
            values = [v[metric] for v in r["scores"]]
            self_hit = values[r["sources"].index(r["rank"])]
            local += self_hit
            expected += Fraction(sum(values), len(values))
            possible += max(values)
            if len(values) > 1:
                other += Fraction(sum(values) - self_hit, len(values) - 1)
                rep += 1
        limit = ceiling([r["target"] for r in rows], metric)
        size = sum(r["order"] for r in rows)
        if any(
            sum(r["scores"][j][metric] for r in rows) > limit
            for j in range(len(rows[0]["sources"]))
        ):
            raise ValueError("Constant bound violated")
        deltas.append((len(rows), float(local - expected)))
        order += size
        n += len(rows)
        constant += limit
        above += int(local > limit)
        vary += int(size > limit)
        perm += expected
        aligned += local
    sizes, diff = np.array(deltas).T
    m = len(groups)
    w = np.random.default_rng(1212).multinomial(m, np.full(m, 1 / m), size=10000)
    lo, hi = np.quantile((w @ diff) / (w @ sizes), [0.025, 0.975])
    return {
        "group": group,
        "metric": metric,
        "n": n,
        "streams": m,
        "order": order,
        "aligned": aligned,
        "expected": format(float(perm), ".6f"),
        "repeated": rep,
        "other": format(float(other), ".6f"),
        "constant": constant,
        "vary": vary,
        "above": above,
        "possible": possible,
        "delta_ppm": round(float(aligned - perm) * 1e6 / n),
        "lo": round(float(lo) * 1e6),
        "hi": round(float(hi) * 1e6),
    }


def tables(rows):
    index = defaultdict(list)
    for r in rows:
        index[tuple(r["sources"])].append(r)
    for key, rs in index.items():
        if key != tuple(x["rank"] for x in rs):
            raise ValueError("Asymmetric block")
    repeat = [rs for rs in index.values() if len(rs) > 1]
    if len(index) != 308 or len(repeat) != 67:
        raise ValueError("Drift in streams")
    counts = []
    for group, n in (
        ("repeat", 259),
        ("all", 500),
        ("separated", 296),
        ("unseen", 111),
        ("novel", 42),
    ):
        groups = repeat if group == "repeat" else list(index.values())
        if group not in ("repeat", "all"):
            groups = [z for rs in groups if (z := [r for r in rs if r[group]])]
        if sum(map(len, groups)) != n:
            raise ValueError("Wrong subgroup")
        counts.extend(summarize(group, groups, k) for k in METRICS)
    if [r["aligned"] for r in counts if r["group"] == "all"] != [221, 220, 212, 144]:
        raise ValueError("S217 drift")
    obs, avg, p, law = exact(
        [[[v["sides"] for v in r["scores"]] for r in rs] for rs in repeat]
    )
    a = counts[2]
    if obs != a["aligned"] or format(float(avg), ".6f") != a["expected"]:
        raise ValueError("Primary mismatch")
    gate = {
        "primary": obs,
        "expected": a["expected"],
        "tail": format(float(p), ".12g"),
        "gain5": int(obs - avg >= 5),
        "positive": int(a["lo"] > 0),
        "significant": int(p < Fraction(1, 20)),
        "repair5": int(a["possible"] - obs >= 5),
        "beats_some": int(a["above"] > 0),
    }
    gate["pursue"] = gate["gain5"] * gate["positive"] * gate["significant"]
    mass = sum(law.values())
    return {
        "plan_exchange_counts.csv": counts,
        "plan_exchange_null.csv": [
            {"hits": k, "ways": law[k], "total": mass} for k in sorted(law)
        ],
        "plan_exchange_gate.csv": [gate],
    }


def stream(root):
    arcs = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    groups = defaultdict(dict)
    ids = {}
    for i in range(1, 501):
        plan, z = [old.checked(p, f, i) for p, f in arcs[:2]]
        if z["input"] != [arcs[j][1][f"case_{i:03d}.json"] for j in (0, 2)]:
            raise ValueError("Unpaired input")
        key = compact(plan["plans"]["joint"]["actions"])
        groups[key][i] = z["decisions"]["original"]
        ids[i] = key
    if len(groups) != 308 or max(map(len, groups.values())) != 13:
        raise ValueError("Blind support drift")
    for i, key in ids.items():
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arcs]
        yield i, [old.checked(p, f, i) for p, f in arcs[2:]], sig, groups[key]


def run(root, paired, refs, published):
    old.private(root)
    tag = old.read(root / grade.STUDY / "protocol.json")
    if (
        old.digest(paired / "paired.json") != tag["paired"]
        or old.digest(refs) != tag["refs"]
        or old.digest(Path(grade.__file__)) != tag["code"]
    ):
        raise ValueError("Changed evaluation")
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": tag["paired"],
        "refs": tag["refs"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (old, model, grade, sep, sep.base, pred)
        ],
        "helpers": model.signature(("score_rule_recovery", "score_stitch_program")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    cohort = old.cohort(paired, refs)
    draws = {}
    rows = []
    for i, items, sig, candidates in stream(root):
        row, stitches = evaluate(i, items, sig, cohort[i - 1], candidates)
        if draws.setdefault(min(candidates), stitches) != stitches:
            raise ValueError("Same actions with different addresses")
        rows.append(row)
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 100 == 0:
            print(i, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
