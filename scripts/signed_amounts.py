"""Numerical ceilings with or without preserving training occurrences inside a bundle."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from amount_resolution import catalog, check_option
from boundary_bundles import train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from marginal_draw import seal
from ordered_maps import bounds
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_capacity import labels
from read_bundle_roles import emit, named_keys
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from signed_lengths import GROUPS, signed
from stitch_topology import structure
from train_typed_links import label_row

SOURCES = {
    "signed_options": "signed_options",
    "typed_construction": "draw_typed_construction",
    "typed_draw": "plan_typed_links",
    "topology": "grade_conditional_links",
}
PRIOR = "3b65ae071f1798970d558d364c1c4c5b3d889bccdd32cb29cd5cfb29d64104b7"
ARMS = ("typed", "any")
LEVELS = ("median", "quantile", "donor", "independent")


def training(data, paired, fit):
    cfg = read(data / "protocol.json")
    if cfg["pilot"] or cfg["files"]["program.npy"] != digest(data / "program.npy"):
        raise ValueError("Wrong training archive")
    keys, vocab, y, off = train_rows(data, paired, cfg, 10000)
    if json.loads(json.dumps([keys, vocab])) != [fit["keys"], fit["vocab"]]:
        raise ValueError("Changed vocabulary")
    decoder = Decoder(keys, vocab)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        seq = z["steps"][:, 0]
    values = np.load(data / "program.npy", allow_pickle=False)
    obs = defaultdict(list)
    idx = {k: i for i, k in enumerate(keys)}
    for (a, b), row in zip(pairwise(off), y.numpy(), strict=True):
        codes = [v[j] for v, j in zip(vocab, row - decoder.offsets[:-1], strict=True)]
        for k, t, r in label_row(keys, codes, seq[a:b], values[a:b]):
            obs[int(row[idx[k]]), t].append(r)
    books = {}
    for h, bank in enumerate(fit["bank"]):
        entries = []
        for kinds, logs, count in bank:
            r = np.array(obs.pop((h, tuple(kinds))))
            if len(r) != count or np.median(r, axis=0).tolist() != logs:
                raise ValueError("Amount support drift")
            entries.append(
                ([catalog(c, col) for c, col in zip(kinds, r.T, strict=True)], kinds, r)
            )
        books[h] = entries
    if obs:
        raise ValueError("Missing type vectors")
    return decoder, books


def donor_mask(c, logs, condition):
    role = c - 2 if c > 4 else c
    unique, index = np.unique(logs, return_inverse=True)
    return np.array([condition(emit((role, float(x)), 0)) for x in unique], dtype=bool)[
        index.reshape(-1)
    ]


def one_donor(kinds, amounts, positions, indices, obj, truth, links):
    same = np.ones(len(amounts), bool)
    for i, j in zip(indices, positions, strict=True):
        a, b, _ = obj["stitches"][i]
        x, y = links[i]["gt"]
        wanted = truth[pair(x, y)]

        def accepts(item, wanted=wanted, a=a, b=b, x=x):
            kind, donor, val, length = wanted
            expected_side = tuple(a if x == donor else b)
            op = (
                ["seam_equal", a, b]
                if item == 0
                else [item[0], b if item[1] else a, a if item[1] else b, item[2]]
            )
            return bool(agreement(kind, val, length, op, expected_side).get("three"))

        same &= donor_mask(kinds[j], amounts[:, j], accepts)
        if not same.any():
            return False
    return bool(same.any())


def one_map(mapping, obj, groups, book, truth, ranks, typed):
    trace = [
        {"gt": (mapping[tuple(a)], mapping[tuple(b)])} if tuple(a) in mapping else None
        for a, b, _ in obj["stitches"]
    ]
    result = np.ones((2, 4), dtype=bool)
    for h, ids, options in groups:
        if len({trace[i] is None for i in ids}) != 1:
            raise ValueError("Split bundle")
        if trace[ids[0]] is None:
            continue
        fixed = [typed[i] for i in ids]
        if options.count(fixed) != 1:
            raise ValueError("Ambiguous chosen types")
        positions = [ranks[i] for i in ids]
        available = np.zeros_like(result)
        for opt, (row, kinds, amounts) in zip(options, book[h], strict=True):
            if [row[j][0][0] for j in positions] != opt:
                raise ValueError("Misordered amounts")
            checks = check_option(row, ids, positions, obj, truth, trace)
            median, quant, indep = [
                all(x is not None for x in checks[j]) for j in (0, 3, -1)
            ]
            donor = median or (
                indep and one_donor(kinds, amounts, positions, ids, obj, truth, trace)
            )
            ok = [median, quant, donor, indep]
            available[1] |= ok
            if opt == fixed:
                available[0] |= ok
        result &= available
    return result.ravel()


def evaluate(s, p, t, ref, decoder, bank, book):
    entry = p["entries"][p["owners"]["early"]]
    obj = entry["drawing"]["geometry"]
    plan = t["plans"]["joint"]
    groups = labels(decoder, plan, bank, obj["stitches"])
    active = {
        k: v[i]
        for k, v, i in zip(decoder.keys, decoder.vocab, plan["picks"], strict=True)
        if i
    }
    tags = named_keys(
        {k: v for k, v in active.items() if len(k) == 1},
        {k: v for k, v in active.items() if len(k) == 2},
        obj["stitches"],
    )
    ranks = [
        next(i for i, (x, y, _) in enumerate(group) if (a, b) == (x, y))
        for _, _, group, a, b in tags
    ]
    parts = signed(structure(obj), structure(json.loads(ref["geometry_text"])))
    truth = expected(*reference(ref))
    vals = bounds(
        parts, lambda m: one_map(m, obj, groups, book, truth, ranks, entry["rules"])
    )
    z = {
        arm + "_" + k: x
        for (x, _), k, arm in zip(
            vals, LEVELS * 2, [a for a in ARMS for _ in LEVELS], strict=True
        )
    }
    for arm, prior in (("typed", "typed"), ("any", "bundle")):
        a, b, c, d = [z[arm + "_" + k] for k in LEVELS]
        if not (
            a == s["metrics"][prior + "_three"]
            and a <= min(b, c) <= max(b, c) <= d <= s["metrics"][prior + "_side"]
        ):
            raise ValueError("Wrong nested ceiling")
    if any(z["typed_" + k] > z["any_" + k] for k in LEVELS):
        raise ValueError("Lost an available label")
    return z


def tables(rows):
    totals = []
    for tag, n in {**GROUPS, "type_fail": 21}.items():
        g = [r["values"] for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Wrong group")
        d = {"support": tag, "n": n, **{k: sum(r[k] for r in g) for k in g[0]}}
        for a in ARMS:
            for b in ("quantile", "donor"):
                d[a + "_" + b + "_extra"] = sum(
                    r[a + "_" + b]
                    and not r[a + "_" + ("quantile" if b == "donor" else "donor")]
                    for r in g
                )
        totals.append(d)
    z = totals[-1]
    action = (
        "joint"
        if z["any_donor"] >= 10
        else "factorized"
        if z["any_independent"] >= 10
        else "continuous"
    )
    return {
        "signed_amounts.csv": totals,
        "signed_amount_decision.csv": [
            {
                "donor": z["any_donor"],
                "independent": z["any_independent"],
                "next": action,
            }
        ],
    }


def run(data, root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    fit = root / "typed_fit/all/done.json"
    old = src["signed_options"][0]
    if not (
        h["signed_options"] == PRIOR
        and old["fit"] == digest(fit)
        and src["typed_draw"][0]["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and all(old["sources"][k] == h[k] for k in list(SOURCES)[1:])
    ):
        raise ValueError("Changed archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/signed-amounts.md")),
        "training": digest(data / "protocol.json"),
        "helpers": {
            **old["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "amount_resolution",
                    "boundary_bundles",
                    "train_typed_links",
                )
            ),
        },
    }
    out = root / "signed_amounts"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed results")
        print("Verified amount ceiling")
        return
    m = read(fit)
    decoder, book = training(data, paired, m)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        s, p, t, _ = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(s["input"][k] != sig[k] for k in list(SOURCES)[1:]):
            raise ValueError("Mismatched design")
        r = {"rank": i, "input": sig, "tags": s["tags"]}
        if "exact" in r["tags"]:
            r["values"] = evaluate(s, p, t, truth[i - 1], decoder, m["bank"], book)
        rows.append(r)
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["signed_amount_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
