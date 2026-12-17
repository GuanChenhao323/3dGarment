"""Decompose request loss before and after retrieving a local image neighborhood."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from bundle_neighbors import K, code, collect, normalized, predict
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_bundle_neighbors import AMOUNTS, PRED
from marginal_draw import seal
from ordered_maps import bounds
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_capacity import labels
from read_bundle_roles import named_keys
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from signed_lengths import GROUPS, signed
from stitch_topology import structure
from train_pair_readout import backbone

SOURCES = {
    "bundle_neighbors": "bundle_neighbors",
    "bundle_neighbor_grade": "grade_bundle_neighbors",
    "signed_amounts": "signed_amounts",
    "typed_draw": "plan_typed_links",
    "draw": "draw_conditional_links",
}
GRADE = "21d014fafcaecd05064448194e8efe6db39cb299cd623700aac1271556e28d97"
SCOPES = (
    "observed",
    "near",
    "shifted",
    "fixed_observed",
    "fixed_near",
    "fixed_shifted",
)


def agrees(item, a, b, target, x):
    kind, donor, value, length = target
    direction = a if x == donor else b
    op = (
        ["seam_equal", a, b]
        if item == 0
        else [item[0], b if item[1] else a, a if item[1] else b, item[2]]
    )
    return bool(agreement(kind, value, length, op, direction).get("three"))


def coverage(rows, fixed, hit, near, shifted):
    matches = [j for j, (kind, logs, _) in enumerate(rows) if hit(kind, logs)]
    selected = [j for j in matches if rows[j][0] == fixed]

    def test(ix):
        return [bool(ix), any(i in near for i in ix), any(i in shifted for i in ix)]

    return test(matches) + test(selected)


def check(mapping, pools, truth, stitches):
    ok = np.ones(len(SCOPES), bool)
    for ix, positions, fixed, med, rows, near, shifted in pools:
        refs = []
        for j in ix:
            a, b = map(tuple, stitches[j][:2])
            if a in mapping:
                refs.append((a, b, truth[pair(mapping[a], mapping[b])], mapping[a]))
        if not refs:
            continue
        if len(refs) != len(ix):
            raise ValueError("Split vector")

        def hit(kinds, logs, positions=positions, refs=refs):
            return all(
                agrees(code(kinds[p], logs[p]), *r)
                for p, r in zip(positions, refs, strict=True)
            )

        if not hit(fixed, med):
            ok &= coverage(rows, fixed, hit, near, shifted)
    return ok


def pool(plan, stitches, codes, decoder, bank, lookup, dist):
    active = {
        k: v[i]
        for k, v, i in zip(decoder.keys, decoder.vocab, plan["picks"], strict=True)
        if i
    }
    tags = named_keys(
        {k: v for k, v in active.items() if len(k) == 1},
        {k: v for k, v in active.items() if len(k) == 2},
        stitches,
    )
    ranks = [
        next(i for i, (x, y, _) in enumerate(group) if (a, b) == (x, y))
        for _, _, group, a, b in tags
    ]
    result = []
    for h, ix, opts in labels(decoder, plan, bank, stitches):
        t = opts.index([codes[j] for j in ix])
        kinds, med, _ = bank[h][t]
        ids, rows = lookup[h]
        near, shift = [
            set(np.argsort(d[ids], kind="stable")[:K].tolist()) for d in dist
        ]
        result.append(
            (ix, [ranks[j] for j in ix], tuple(kinds), med, rows, near, shift)
        )
    return result


def evaluate(items, ref, decoder, bank, lookup, dist):
    b, g, a, t, d = items
    obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
    v = t["plans"]["joint"]
    codes = b["rules"]["typed"]
    if predict(v, obj, codes, decoder, bank, lookup, dist) != b["rules"]:
        raise ValueError("Changed blind selection")
    pools = pool(v, obj["stitches"], codes, decoder, bank, lookup, dist)
    truth = expected(*reference(ref))
    parts = signed(structure(obj), structure(json.loads(ref["geometry_text"])))
    result = bounds(parts, lambda m: check(m, pools, truth, obj["stitches"]))
    z = {k: x for k, (x, _) in zip(SCOPES, result, strict=True)}
    z.update(full=a["values"]["any_donor"], fixed_full=a["values"]["typed_donor"])
    for k in ("typed", "fixed", "joint", "shift"):
        z[k] = g["scores"][k]["signed_program"]
    if not (
        z["typed"]
        <= z["fixed_observed"]
        == z["fixed_full"]
        <= z["observed"]
        <= z["full"]
        and z["joint"] <= z["near"] <= z["observed"]
        and z["shift"] <= z["shifted"] <= z["observed"]
        and z["fixed"] <= z["fixed_near"] <= min(z["near"], z["fixed_observed"])
        and z["typed"] <= z["fixed_shifted"] <= min(z["shifted"], z["fixed_observed"])
    ):
        raise ValueError("Wrong support nesting")
    return {
        **z,
        "aligned_only": int(z["near"] > z["shifted"]),
        "shifted_only": int(z["near"] < z["shifted"]),
    }


def decision(total, d):
    a = d["full"] - d["observed"]
    b = d["observed"] - d["near"]
    return {
        "median_loss": a,
        "shortlist_loss": b,
        "ranking_loss": d["near"] - d["joint"],
        "next": "ranking"
        if d["near"] >= 8 and total["near"] > total["shifted"]
        else "representation"
        if a > b
        else "input",
    }


def tables(rows):
    out = []
    for tag, n in {**GROUPS, "type_fail": 21}.items():
        g = [r["metrics"] for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Missing design")
        out.append({"support": tag, "n": n, **{k: sum(x[k] for x in g) for k in g[0]}})
    return {
        "bundle_pool.csv": out,
        "bundle_pool_decision.csv": [decision(out[0], out[-1])],
    }


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in SOURCES}
    fit = root / "typed_fit/all/done.json"
    pred = src["bundle_neighbors"][0]
    if not (
        h["bundle_neighbors"] == PRED
        and h["bundle_neighbor_grade"] == GRADE
        and h["signed_amounts"] == AMOUNTS
        and pred["data"] == digest(data / "protocol.json")
        and pred["plain"] == digest(plain / "done.json")
        and src["typed_draw"][0]["fit"] == digest(fit)
        and pred["sources"]["typed_draw"] == h["typed_draw"]
        and pred["sources"]["draw"] == h["draw"]
    ):
        raise ValueError("Changed predictions")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "plan": digest(Path("docs/neighbor-support.md")),
        "helpers": {
            **src["bundle_neighbor_grade"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "signed_lengths",
                    "ordered_maps",
                    "train_pair_readout",
                )
            ),
        },
    }
    out = root / "neighbor_support"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed tables")
        print("Verified neighbor support")
        return
    truth = cohort(paired, refs)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, cfg2 = backbone(features, data, serial, plain, "val")
    if cfg != cfg2 or cfg["paired"] != stamp["paired"]:
        raise ValueError("Wrong features")
    dist = -(normalized(q) @ normalized(x).T).numpy()
    model = read(fit)
    dec, lookup = collect(data, paired, cfg, model)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        b, g, a, t, _d = items
        if not (
            b["input"]["draw"] == sig["draw"] == g["input"]["draw"]
            and g["input"]["bundle_neighbors"] == sig["bundle_neighbors"]
            and g["input"]["signed_amounts"] == sig["signed_amounts"]
            and b["input"]["typed_draw"]
            == sig["typed_draw"]
            == a["input"]["typed_draw"]
        ):
            raise ValueError("Unpaired rank")
        r = {"rank": i, "input": sig, "tags": g["tags"]}
        if "exact" in g["tags"]:
            r["metrics"] = evaluate(
                items, truth[i - 1], dec, model["bank"], lookup, dist[[i - 1, i % 500]]
            )
        rows.append(r)
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["bundle_pool.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
