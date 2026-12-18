"""Compare numerical support with nonzero rotations and fixed constants."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from marginal_draw import seal
from paired8_transfer import load_sources
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from raw_request_execution import HASH
from raw_request_support import METHODS, level, pool, propose
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

PLAN = Path("docs/raw-request-controls.md")
N = 9999


def cycles(rot):
    out = {}
    sizes = []
    for start in rot:
        if start in out:
            continue
        i, k = start
        group = []
        while True:
            if (i, k) in out:
                raise ValueError("Overlapping rotations")
            out[i, k] = (len(sizes), len(group), group)
            group.append(i)
            i = rot[i, k][0]
            if i == start[0]:
                break
        if len(group) < 2 or group != sorted(group):
            raise ValueError("Bad group")
        sizes.append(len(group))
    return out, sizes


def constant(key):
    a, b = key
    return [
        [t, u, v, x]
        for t, x in (("gather", 1.1), ("ease", 0.05))
        for u, v in ((a, b), (b, a))
    ]


def assess(row, case, old, ref, groups):
    i = row["rank"]
    sig, p, rows = case[i]
    if sig != row["input"]:
        raise ValueError("Input changed")
    r = {"rank": i, "complete": row["complete"], "missing": []}
    if not row["complete"]:
        return r
    truth = expected(*reference(ref))
    links = old["proof"]["program"]["initial"]
    for (j, _, nxt, scores), link, s, (key, _, ops) in zip(
        row["events"], links, p.stitches, rows, strict=True
    ):
        if link["stitch"] != j or pair(s.a, s.b) != key:
            raise ValueError("Stitch drift")
        a, b = link["gt"]
        label = truth[pair(a, b)]
        side = tuple(s.a if tuple(a) == label[1] else s.b)

        def hit(options, label=label, side=side):
            return int(level(options, label, side) == 3)

        if hit(ops):
            if scores[METHODS.index("either")] != 3:
                raise ValueError("Original drift")
            continue
        group, idx, members = groups.get((i, key), (-1, 0, []))
        hits = []
        for source in members[idx:] + members[:idx]:
            v = case[source][1]
            t, m = propose(key, [v.edge(x).length() for x in key], ops)
            hits.append(hit(t + m))
        if (members and members[(idx + 1) % len(members)] != nxt) or (
            not members and nxt
        ):
            raise ValueError("Different control")
        for name, k in (("aligned", 0), ("rotated", 1)):
            if bool(hits and hits[k]) != (scores[METHODS.index(name)] == 3):
                raise ValueError("Expansion drift")
        r["missing"].append(
            {
                "stitch": j,
                "group": group,
                "hits": hits,
                "plain": hit([["seam_equal", *key]]),
                "constant": int(bool(members) and hit(constant(key))),
                "kind": label[0],
            }
        )
    return r


def summarize(row, shifts):
    if not row["complete"]:
        return Counter(), np.zeros(N, dtype=bool)
    missing = row["missing"]
    d = [v for v in missing if not v["plain"]]

    def covered(items, k):
        return int(all(v["hits"] and v["hits"][k] for v in items))

    a, b = covered(missing, 0), covered(missing, 1)
    orig = int(not missing)
    base = int(not d)
    aligned = covered(d, 0)
    rotated = covered(d, 1)
    substitute = int(all(any(v["hits"][1:]) for v in d))
    constant = int(all(v["constant"] for v in d))
    win = np.ones(N, dtype=bool)
    for v in d:
        hits = v["hits"]
        if not hits:
            win[:] = False
            break
        win &= np.asarray(hits, dtype=bool)[shifts[v["group"]]]
    if win.any() and not substitute:
        raise ValueError("Impossible rotation hit")
    return Counter(
        complete=1,
        either=orig,
        previous=a,
        previous_shift=b,
        base=base,
        aligned=aligned,
        single=rotated,
        constant=constant,
        substitute=substitute,
        unique=aligned * (1 - substitute),
        gain_constant=aligned * (1 - constant),
        loss_constant=constant * (1 - aligned),
        selected=a * (1 - b) * (1 - base),
    ), win


def decision(counts, high):
    return int(
        counts["aligned"] > max(counts["constant"], high)
        and counts["gain_constant"] > 0
    )


def tables(rows, sizes):
    if [x["rank"] for x in rows] != list(range(1, 501)):
        raise ValueError("Cohort drift")
    rng = np.random.default_rng(1218)
    shifts = [rng.integers(1, s, size=N) for s in sizes]
    agg = []
    hist = []
    data = [summarize(r, shifts) for r in rows]
    for scope in ("all", "selected"):
        c = Counter()
        wins = np.zeros(N, dtype=int)
        for d, w in data:
            if scope == "all" or d["selected"]:
                c.update(d)
                wins += w
        if (
            scope == "all"
            and (c["complete"], c["either"], c["previous"], c["previous_shift"])
            != (126, 71, 76, 73)
        ) or c["selected"] != 3:
            raise ValueError("Wrong counts")
        lo, hi = map(int, np.quantile(wins, [0.025, 0.975], method="inverted_cdf"))
        keys = (
            "complete",
            "either",
            "previous",
            "previous_shift",
            "base",
            "aligned",
            "single",
            "constant",
            "substitute",
            "unique",
            "gain_constant",
            "loss_constant",
        )
        agg.append(
            {
                "scope": scope,
                "n": 500 if scope == "all" else c["selected"],
                **{k: c[k] for k in keys},
                "draws": N,
                "exceed": int(sum(wins >= c["aligned"])),
                "mean_milli": round(float(wins.mean()) * 1000),
                "low": lo,
                "high": hi,
                "advance": decision(c, hi) if scope == "all" else -1,
            }
        )
        hist.extend(
            {"scope": scope, "additional": int(k) - c["base"], "count": n}
            for k, n in sorted(Counter(wins).items())
        )
    return {"raw_request_controls.csv": agg, "raw_request_rotations.csv": hist}


def run(root, val, adr, refs, first, published):
    private(root)
    base = root / "raw_request_support"
    m, f = inputs(base, "all", "raw_request_support")
    hashes, get, _, cases, texts, targets = load_sources(val, adr, refs)
    if (
        digest(base / "all/done.json") != HASH
        or m["models"] != hashes
        or m["refs"] != digest(refs)
    ):
        raise ValueError("Different archive")
    out = root / "raw_request_controls"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "numpy": np.__version__,
        "base": HASH,
        "helpers": {
            **m["helpers"],
            **signature(("raw_request_support", "raw_request_execution")),
        },
    }
    case, rot = pool(get, texts["program"])
    groups, sizes = cycles(rot)
    if published:
        prev, s = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, s, i) for i in range(1, 501)], sizes)
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published results changed")
        print("Verified rotation draws")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        if cases[i - 1]["design_id"] != targets[i - 1]["design_id"]:
            raise ValueError("Design drift")
        row = checked(base, f, i)
        rows.append(assess(row, case, get(i)[1], targets[i - 1], groups))
    seal(out, stamp, rows, first, {} if first else tables(rows, sizes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
