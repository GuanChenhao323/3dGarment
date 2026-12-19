"""Program feasibility on matched joint training runs, before any coordinates are chosen."""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from anonymous_pattern import plan
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_typed_links import SUPPORT, diagnostic
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_relabeling import LEVELS, cost, groups, incidence
from read_bundle_roles import emit, named_keys
from repeat_typed_grade import ALL, PRIOR
from resolve_program_symmetry import peel
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval
from train_typed_links import ARMS

SOURCES = {
    "typed_draw": "plan_typed_links",
    "typed_grade": "grade_typed_links",
    "typed_repeat_draw": "repeat_typed_draw",
    "typed_repeat_grade": "repeat_typed_grade",
}
CHOICES = ("operations", "mode", "bundle", "independent")
PAIRS = (
    ("marginal", "mode"),
    ("shuffled", "operations"),
    ("typed", "mode"),
    ("typed", "bundle"),
    ("typed", "independent"),
)


def op(a, b, code):
    if not code:
        return ["seam_equal", a, b]
    k, j, v = code
    return [k, (a, b)[j], (b, a)[j], v]


def catalog(m):
    options = []
    h = 0
    for key, group in zip(m["keys"], m["vocab"], strict=True):
        local = []
        for v in group:
            bank = m["bank"][h]
            h += 1
            vectors = []
            if len(key) == 2 and v:
                for types, logs, count in bank:
                    if not count or len(types) != len(v):
                        raise ValueError("Missing training type")
                    vectors.append(
                        [
                            emit((c - 2 if c > 4 else c, r), 0)
                            for c, r in zip(types, logs, strict=True)
                        ]
                    )
                if not vectors:
                    raise ValueError("Empty bundle")
            local.append(
                (
                    tuple(map(tuple, v)) if len(key) == 2 else tuple(v),
                    vectors,
                    [e[2] for e in bank],
                )
            )
        options.append((tuple(key), local))
    if h != len(m["bank"]):
        raise ValueError("Catalog drift")
    return options


def decode(v, options):
    masks = {}
    seams = {}
    address = {}
    by_pair = {}
    for j, (k, group) in zip(v["picks"], options, strict=True):
        if not j:
            continue
        shape, labels, counts = group[j]
        if len(k) == 1:
            masks[k] = shape
            continue
        seams[k] = shape
        by_pair[k] = set(range(len(labels)))
        for idx, (i, h, _) in enumerate(shape):
            address[k[0], k[1], i, h] = (
                [z[idx] for z in labels],
                int(np.argmax(counts)),
            )
    _, stitches, _ = plan(v["actions"])
    if stitches != v["stitches"] or v["slots"] != [k[0] for k in sorted(masks)]:
        raise ValueError("Wrong actions")
    tags = named_keys(masks, seams, stitches)
    choices = {}
    for (a, b, _), (p, q, _, i, j), pred, mode in zip(
        stitches, tags, v["operations"], v["mode"], strict=True
    ):
        vals, t = address[p, q, i, j]
        by_pair[p, q].intersection_update(h for h, x in enumerate(vals) if x == pred)
        if mode != vals[t]:
            raise ValueError("Wrong training mode")
        a, b = tuple(a), tuple(b)
        choices[pair(a, b)] = (
            [op(a, b, pred)],
            [op(a, b, mode)],
            [op(a, b, z) for z in vals],
        )
    if not all(by_pair.values()) or len(choices) != len(address):
        raise ValueError("Invalid vector transfer")
    return choices


def assign(c):
    i, j = linear_sum_assignment(c)
    return int(c[i, j].sum())


def block_cost(options, dest, truth, mapping):
    if len(options) != len(dest):
        raise ValueError("Multiplicity changed")
    # All rows within a panel pair index the same ordered vector bank.
    totals = []
    for family in zip(*options, strict=True):
        matrices = []
        for vector in zip(*family, strict=True):
            mat = np.array(
                [
                    [[cost(o, truth[q], mapping, k) for k in LEVELS] for q in dest]
                    for o in vector
                ],
                dtype=int,
            )
            matrices.append(mat)
        totals.append([min(assign(a[:, :, j]) for a in matrices) for j in range(3)])
    slots = np.minimum.reduce(matrices)
    totals.append([assign(slots[:, :, j]) for j in range(3)])
    return np.array(totals)


def solve(choices, truth):
    src, ls = peel(incidence(choices))
    dest, rs = peel(incidence(truth))
    ref = groups(truth, {u: u for u in incidence(truth)})
    seen = groups(choices, {u: u for u in incidence(choices)})
    cache = {}

    def price(u, v, x, y):
        key = u, v, x, y
        if key not in cache:
            cache[key] = block_cost(
                [choices[p] for p in seen[tuple(sorted((u, v)))]],
                ref[tuple(sorted((x, y)))],
                truth,
                {u: x, v: y},
            )
        return cache[key]

    best = None
    for f in nx.algorithms.isomorphism.MultiGraphMatcher(
        src, dest, node_match=lambda a, b: a["profile"] == b["profile"]
    ).isomorphisms_iter():
        total = np.zeros((4, 3), dtype=int)
        for u, v in seen:
            if u in f and v in f:
                total += price(u, v, f[u], f[v])
        for (u, n), a in ls.items():
            b = rs[f[u], n]
            c = np.array([[price(u, i, f[u], j) for j in b] for i in a])
            for t, k in np.ndindex(4, 3):
                total[t, k] += assign(c[:, :, t, k])
        best = total if best is None else np.minimum(total, best)
        if not best.any():
            break
    if best is None:
        return None
    if (
        (np.diff(best, axis=1) < 0).any()
        or (best[2] > best[:2]).any()
        or (best[3] > best[2]).any()
    ):
        raise ValueError("Relaxation nesting")
    return dict(zip(CHOICES, best.tolist(), strict=True))


def evaluate(v, top, prev, options, truth, cache):
    if diagnostic(v, truth) != prev:
        raise ValueError("Changed named scores")
    valid = "actions" in v
    edits = None
    if valid:
        key = tuple(v["actions"]), tuple(v["slots"]), str(v["operations"])
        if key not in cache:
            data = decode(v, options)
            if (len(data) == len(truth)) != bool(top["stitches"]):
                raise ValueError("Wrong stitch count")
            cache[key] = solve(data, truth) if top["stitches"] else None
        edits = cache[key]
    if top["incidence"] and not edits:
        raise ValueError("Lost graph")
    r = {
        "invalid": int(not valid),
        "count": int(valid and not top["stitches"]),
        "graph": int(bool(top["stitches"]) and not edits),
        "mapped": int(bool(edits)),
        "incidence": top["incidence"],
    }
    for k in CHOICES:
        for j, l in enumerate(LEVELS):
            r[k + "_" + l] = int(bool(edits) and not edits[k][j])
        if k in prev:
            r[k + "_named"] = prev[k]["full_rule"]
            if r[k + "_named"] > r[k + "_three"]:
                raise ValueError("Excluded a named recovery")
    return {**r, "edits": edits}


def one(src, sig, ref, options):
    d, g, x, y = (src[k] for k in SOURCES)
    if (
        g["input"][0] != sig["typed_draw"]
        or x["input"] != sig["typed_draw"]
        or y["input"] != [sig["typed_repeat_draw"], sig["typed_grade"]]
        or x["joint"] != d["plans"]["joint"]
    ):
        raise ValueError("Unpaired archive")
    truth = expected(*reference(ref))
    plans = {ALL[0]: d["plans"], **x["plans"]}
    cache = {}
    runs = {}
    for s in ALL:
        r = y["runs"][s]
        runs[s] = {
            m: evaluate(
                plans[s][m], r["scores"][m], r["rules"][m], options, truth, cache
            )
            for m in ARMS
        }
    return {"runs": runs, **{k: y[k] for k in ("group", "unseen", "novel")}}


def tables(rows, first):
    counts, paired, averages = [], [], []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Different stratum")
        if not g:
            continue
        for s in ALL:
            for m in ARMS:
                items = [r["runs"][s][m] for r in g]
                totals = {k: sum(x[k] for x in items) for k in items[0] if k != "edits"}
                counts.append(
                    {"support": tag, "seed": s, "model": m, "n": len(g), **totals}
                )
        columns = []
        for m, k in PAIRS:
            values = []
            for s in ALL:
                diff = np.array(
                    [
                        r["runs"][s]["typed"]["operations_three"]
                        - r["runs"][s][m][k + "_three"]
                        for r in g
                    ]
                )
                paired.append(
                    {
                        "support": tag,
                        "seed": s,
                        "control": m,
                        "reader": k,
                        "n": len(g),
                        "gain": int(sum(diff > 0)),
                        "loss": int(sum(diff < 0)),
                    }
                )
                values.append(diff)
            columns.append(np.mean(values, axis=0))
        if not first:
            d = np.stack(columns, axis=1)
            clusters = cluster([r["group"] for r in g], d)
            for (m, k), (v, lo, hi), t in zip(
                PAIRS, interval(d), clusters, strict=True
            ):
                if v != t["delta_ppm"]:
                    raise ValueError("Bootstrap estimate")
                averages.append(
                    {
                        "support": tag,
                        "control": m,
                        "reader": k,
                        "n": len(g),
                        "delta_ppm": v,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": t["groups"],
                        "group_lo": t["lo_ppm"],
                        "group_hi": t["hi_ppm"],
                    }
                )
    t = {"typedbound_counts.csv": counts, "typedbound_pairs.csv": paired}
    if averages:
        t["typedbound_mean.csv"] = averages
    return t


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "program_relabeling",
                "resolve_program_symmetry",
                "read_bundle_roles",
                "cluster_plan_rules",
                "marginal_draw",
                "score_rule_recovery",
            )
        ),
        "origin": {k: digest(root / k / "all/done.json") for k in src},
        "paired": digest(paired / "paired.json"),
        "refs": digest(refs),
        "plan": digest(Path("docs/typed-program-capacity.md")),
    }
    a, b, c, d = (src[k][0] for k in SOURCES)
    bank = root / "typed_fit/all/done.json"
    if not (
        a["paired"] == c["paired"] == meta["paired"]
        and a["fit"] == digest(bank)
        and b["refs"] == meta["refs"]
        and b["draw"] == c["baseline"] == meta["origin"]["typed_draw"]
        and d["baseline"] == PRIOR == meta["origin"]["typed_grade"]
        and d["predictions"] == meta["origin"]["typed_repeat_draw"]
    ):
        raise ValueError("Changed originals")
    out = root / "typed_capacity"
    options = catalog(read(bank))
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        data = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
        rows.append({"rank": i, "input": sig, **one(data, sig, truth[i - 1], options)})
        if i % 100 == 0:
            print(i, flush=True)
    t = tables(rows, first)
    part = "first" if first else "all"
    if not published:
        seal(out, meta, rows, first, t)
    old, index = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed experiment")
    for row in rows:
        if {**row, "source": digest(out / "protocol.json")} != checked(
            out, index, row["rank"]
        ):
            raise ValueError("Inconsistent cross")
    for name, data in t.items():
        path = out / part / name
        if path.read_bytes() != render(data) or (
            published and Path("reports", name).read_bytes() != render(data)
        ):
            raise ValueError("Different result")
        print(name, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
