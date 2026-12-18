"""Replace up to two generated panels with panels predicted from the same image."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import plan
from boundary_bundles import compile_actions, encode, load
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import load as lookup
from fit_stitch_address_table import predict
from paired_program_peers import DEVELOPMENT, DRAW, archive
from plan_presence_mass import PLANS
from predict_stitch_program import digest
from propose_bundle_graphs import FIT, Search
from redraw_drafts import DRAW as SMALL
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import predictions
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

PLAN = Path("docs/contact-swap.md")
POLICIES = ("fixed", "free", "rotated")
HOSTS = ("program", "geometry")


def named_donor(dec, z, base, drawing):
    ids = np.asarray(base["picks"]) + dec.offsets[:-1]
    replay = dec.unpack(ids, *dec.costs(z))
    if (
        replay["actions"] != base["actions"]
        or abs(replay["fine"] - base["regret"]) > 1e-5
    ):
        raise ValueError("Joint replay")
    if drawing["status"] != "ok":
        return None
    g = drawing["geometry"]
    names, seams, _ = plan(base["actions"])
    slots = [
        k[0] for k, v in zip(dec.keys, base["picks"], strict=True) if len(k) == 1 and v
    ]
    if (
        names != [p["name"] for p in g["panels"]]
        or seams != g["stitches"]
        or slots != sorted(slots)
    ):
        raise ValueError("Anonymous order")
    lut = dict(zip(names, slots, strict=True))
    out = {
        **g,
        "panels": [{**p, "name": lut[p["name"]]} for p in g["panels"]],
        "stitches": [[[lut[a], i], [lut[b], j], f] for (a, i), (b, j), f in seams],
    }
    if compile_actions(encode(out)) != base["actions"]:
        raise ValueError("Named roundtrip")
    return out


def selections(names, n):
    for k in range(n + 1):
        yield from combinations(sorted(names), k)


def patches(host, donor):
    for common in selections(host & donor, 2):
        for minus in selections(host - donor, 2 - len(common)):
            for plus in selections(donor - host, 2 - len(common)):
                if common or minus or plus:
                    yield tuple(sorted(common + minus)), tuple(sorted(common + plus))


def outside(edges, names):
    return [
        i
        for i, (a, b, _) in enumerate(edges)
        if a[0] not in names and b[0] not in names
    ]


def replace(h, d, old, new):
    keep = outside(h["stitches"], old)
    joins = [s for s in d["stitches"] if s[0][0] in new or s[1][0] in new]
    if not keep or 2 * len(keep) < len(h["stitches"]) or len(keep) < len(joins):
        return "budget", None
    if not set(new).issubset(p[0] for s in joins for p in s[:2]):
        return "isolated", None
    panels = [p for p in h["panels"] if p["name"] not in old] + [
        p for p in d["panels"] if p["name"] in new
    ]
    edges = [h["stitches"][i] for i in keep] + joins
    g = {
        "meta": {**h["meta"], "n_panels": len(panels), "n_stitches": len(edges)},
        "panels": sorted(panels, key=lambda p: p["name"]),
        "stitches": edges,
    }
    try:
        v = encode(g)
    except (ValueError, KeyError):
        return "contact", None
    return "ok", (g, v, keep)


def scorer(dec, z, next_z):
    scores = np.column_stack((z, next_z))
    options = {}
    for k, words, a, b in zip(
        dec.keys, dec.vocab, dec.offsets[:-1], dec.offsets[1:], strict=True
    ):

        def word(w, k=k):
            return tuple(w) if len(k) == 1 else tuple(map(tuple, w))

        w = scores[a:b] - scores[a]
        options[k] = (
            {word(v): value for v, value in zip(words, w, strict=True)},
            w.min(0),
        )

    def score(graph):
        total = np.zeros(2)
        for k, v in graph.items():
            if k in options:
                lookup, floor = options[k]
                total += lookup.get(v, floor)
        return total

    return score


def contact_change(first, second, old):
    return sum(
        a != b
        for k, v in first.items()
        if len(k) == 1 and k[0] not in old
        for a, b in zip(v, second[k], strict=True)
    )


def choose(text, host, d, score, tables):
    stats = Counter()
    row = {
        "status": "ok",
        "counts": stats,
        "edits": {},
        "choices": dict.fromkeys(POLICIES, "host"),
    }
    try:
        _, ops, _ = parse_output(text, host)
    except ERRORS:
        row["status"] = "rejected"
        return row
    if d is None:
        row["status"] = "no_donor"
        return row
    h = json.loads(text)
    if (
        h["meta"]["units"] != d["meta"]["units"]
        or h["meta"].get("compact_mirror")
        or d["meta"].get("compact_mirror")
    ):
        row["status"] = "units"
        return row
    h["panels"].sort(key=lambda x: x["name"])
    try:
        original = encode(h)
    except (KeyError, ValueError):
        row["status"] = "unsupported"
        return row
    if host == "program" and ops is None:
        row["status"] = "no_program"
        return row
    baseline = score(original)
    row["baseline"] = baseline.tolist()
    best = {}
    a, b = ({p["name"] for p in g["panels"]} for g in (h, d))
    for old, new in patches(a, b):
        state, payload = replace(h, d, old, new)
        if state != "ok":
            stats[state] += 1
            continue
        g, v, keep = payload
        if v == original:
            stats["identical"] += 1
            continue
        changes = contact_change(original, v, old)
        stats["legal"] += 1
        stats["fixed"] += int(changes == 0)
        delta = score(v) - baseline
        for m in POLICIES:
            if m == "fixed" and changes:
                continue
            gain = float(delta[int(m == "rotated")])
            key = (-gain, len(old) + len(new), old, new)
            if gain > 1e-9 and (m not in best or key < best[m][0]):
                best[m] = (key, g, keep, changes, delta.tolist())
    known = {}
    for m in POLICIES:
        if m not in best:
            continue
        ((_, _, old, new), g, keep, changes, delta) = best[m]
        who = known.setdefault((old, new), m)
        row["choices"][m] = who
        if who != m:
            continue
        if host == "program":
            codes = predict(g, tables)[0]["procedure"]
            g = {
                **g,
                "relations": [h["relations"][i] for i in keep] + codes[len(keep) :],
            }
        out = compact(g)
        rec = {
            "old": old,
            "new": new,
            "kept": keep,
            "changes": changes,
            "gain": delta,
            "text": out,
        }
        try:
            _, new_ops, _ = parse_output(out, host)
            rec["invalid"] = int(host == "program" and new_ops is None)
        except ERRORS:
            rec["invalid"] = 1
        row["edits"][who] = rec
    return row


@torch.no_grad()
def run(features, data, serial, plain, val, draw, fit, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = [
        (root / "plans", "plan_conditional_links", PLANS),
        (root / "draw", "draw_conditional_links", SMALL),
        (draw, "project_stitch_addresses", DRAW),
    ]
    files = []
    for path, code, h in sources:
        if digest(path / "all/done.json") != h:
            raise ValueError("Changed source")
        meta, f = inputs(path, "all", code)
        files.append(f)
    tables = lookup(val.parent / "paired", fit, "all")
    info, texts = predictions(val)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    weights = root.parent / "fit"
    if (
        meta["fit"] != digest(fit / "all/done.json")
        or meta["paired"] != info["paired"]
        or digest(weights / "all/done.json") != FIT
        or len(x) != 500
        or cfg["paired"]
        != "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"
        or info["source"]
        != "d69f60c5fab8e9bc36aa9806ced52b777949ff453c0bb4ffb538affca6be8a3b"
    ):
        raise ValueError("Different models")
    net, keys, vocab = load(weights, data, plain, cfg, x)
    dec = Search(keys, vocab)
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy().astype(float)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [h for _, _, h in sources],
        "fit": FIT,
        "lookup": meta["fit"],
        "development": DEVELOPMENT,
        "codec": digest(Path("sewable/gen/stitch_program.py")),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "plan_conditional_links",
                    "draw_conditional_links",
                    "project_stitch_addresses",
                    "anonymous_pattern",
                    "boundary_bundles",
                    "train_pair_readout",
                    "propose_bundle_graphs",
                    "decode_boundary_bundles",
                    "select_by_draft",
                    "compare_vertex_transfer",
                    "paired_program_peers",
                    "paired_endpoint",
                    "redraw_drafts",
                    "plan_presence_mass",
                )
            ),
        },
    }

    def evaluate(i, name):
        base, item, parent = [
            checked(path, f, i) for (path, _, _), f in zip(sources, files, strict=True)
        ]
        if (
            parent["design"] != info["cases"][i - 1]["design_id"]
            or item["input"] != files[0][name]
        ):
            raise ValueError("Unpaired")
        g = named_donor(
            dec,
            z[i - 1],
            base["plans"]["joint"],
            item["drawings"][item["owners"]["joint"]]["free"]["drawing"],
        )
        score = scorer(dec, z[i - 1], z[i % 500])
        results = {m: choose(texts[m][i - 1], m, g, score, tables) for m in HOSTS}
        if any(
            (r["status"] == "rejected") != ("invalid" in parent["drawings"][m])
            for m, r in results.items()
        ):
            raise ValueError("Rejection changed")
        return {"input": [f[name] for f in files], "hosts": results}

    rows = archive(root / "contact_swap", stamp, first, evaluate)
    for m in HOSTS:
        rec = [r["hosts"][m] for r in rows]
        print(
            m,
            Counter(r["status"] for r in rec),
            {k: sum(r["choices"][k] != "host" for r in rec) for k in POLICIES},
            "invalid",
            sum(v["invalid"] for r in rec for v in r["edits"].values()),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "val", "draw", "fit", "root"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
