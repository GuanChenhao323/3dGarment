"""Seal image-conditioned numbers on generated Typed graphs without using references."""

import argparse
from pathlib import Path

import numpy as np
from anonymous_pattern import plan
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_bundle_axis import load_fit, proposals
from fit_edge_budgets import hidden
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from read_bundle_roles import emit, named_keys
from repeat_typed_grade import ALL
from seam_fragments import signature

POLICIES = ("median", "mean", "axis", "full", "shift")
SOURCES = {"typed_draw": "plan_typed_links", "typed_repeat_draw": "repeat_typed_draw"}


def code(c, r):
    return emit((c - 2 if c > 4 else c, float(r)), 0)


def addresses(v, bank):
    masks = {}
    seams = {}
    locate = {}
    starts = np.cumsum([0] + list(map(len, bank["vocab"])))
    for h, (k, j) in enumerate(zip(bank["keys"], v["picks"], strict=True)):
        if not j:
            continue
        k = tuple(k)
        items = bank["vocab"][h][j]
        if len(k) == 1:
            masks[k] = items
        else:
            seams[k] = [tuple(x) for x in items]
            for t, (a, b, _) in enumerate(items):
                locate[k[0], k[1], a, b] = int(starts[h] + j), t
    _, stitches, _ = plan(v["actions"])
    tags = named_keys(masks, seams, stitches)
    slots = [locate[p, q, i, j] for p, q, _, i, j in tags]
    if len(slots) != len(locate) or stitches != v["stitches"]:
        raise ValueError("Different assignments")
    candidates = {}
    for (h, t), pred in zip(slots, v["operations"], strict=True):
        entries = bank["bank"][h]
        candidates.setdefault(h, set(range(len(entries)))).intersection_update(
            j
            for j, (types, logs, _) in enumerate(entries)
            if code(types[t], logs[t]) == pred
        )
    if any(len(z) != 1 for z in candidates.values()):
        raise ValueError("No unique training vector for the predicted operations")
    return [(h, next(iter(candidates[h])), t) for h, t in slots]


def predict(v, bank, weights, x, shift):
    if "actions" not in v:
        raise ValueError("Unexpected rejection in frozen proposals")
    slots = addresses(v, bank)
    codes = {m: [] for m in POLICIES}
    values = {}
    for h, j, t in slots:
        key = f"{h}_{j}"
        types, logs, _ = bank["bank"][h][j]
        if key not in values:
            values[key] = (
                proposals(weights[key], x, shift)
                if any(types)
                else {m: logs for m in POLICIES[1:]}
            )
        for m in POLICIES:
            codes[m].append(
                code(types[t], logs[t] if m == "median" else values[key][m][t])
            )
    if codes["median"] != v["operations"]:
        raise ValueError("Changed original")
    return {"codes": codes, "slots": [list(s) for s in slots]}


def run(features, data, serial, plain, root, first, published):
    private(root)
    _, _, _, _, cfg, x = hidden(features, data, serial, plain, root, "val")
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    fit = root / "typed_fit/all/done.json"
    if (
        src["typed_draw"][0]["fit"] != digest(fit)
        or src["typed_draw"][0]["paired"] != cfg["paired"]
        or src["typed_repeat_draw"][0]["baseline"]
        != digest(root / "typed_draw/all/done.json")
    ):
        raise ValueError("Changed source")
    bank = read(fit)
    weights = load_fit(root, data, cfg)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "fit_bundle_axis",
                "fit_edge_budgets",
                "read_bundle_roles",
                "train_pair_readout",
                "marginal_draw",
            )
        ),
        "spec": digest(Path("docs/bundle-axis.md")),
        "paired": cfg["paired"],
        "origin": {k: digest(root / k / "all/done.json") for k in src},
        "fit": digest(root / "axis_fit/full.json"),
    }
    out = root / "axis_numbers"
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        a, b = (checked(root / k, f, i) for k, (_, f) in src.items())
        if b["input"] != sig["typed_draw"]:
            raise ValueError("Unpaired predictions")
        runs = {
            s: predict(
                (a["plans"] if s == ALL[0] else b["plans"][s])["typed"],
                bank,
                weights,
                x[i - 1],
                x[i % 500],
            )
            for s in ALL
        }
        rows.append({"rank": i, "input": sig, "runs": runs})
    part = "first" if first else "all"
    if not published:
        seal(out, meta, rows, first)
    old, idx = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed setup")
    for r in rows:
        if checked(out, idx, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed numbers")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
