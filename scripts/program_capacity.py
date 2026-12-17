"""Bound independent request recovery from all typed options on a generated drawing."""

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from exchange_programs import ORIGINAL
from grade_program_exchange import VERIFY
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from read_bundle_roles import emit, named_keys
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected, pair, score
from score_stitch_program import reference
from seam_fragments import signature
from verify_typed_transfer import CONTROL

from sewable.gen.stitch_program import expand

LIMIT = 64
PRED = "bb873664f6b903f13580160c96f5246a0aac2078cb0e39effa46b1bad3e8f888"
SOURCES = {
    "program_exchange": "exchange_programs",
    "typed_draw": "plan_typed_links",
    "typed_transfer": "transfer_typed_links",
    "typed_verify": "verify_typed_transfer",
    "neutral_grade": "grade_neutral_joint",
    "draw": "draw_conditional_links",
}
FIELDS = ("kind", "side", "three")
STAGES = tuple(f"{level}_{t}" for level in ("seam", "bundle") for t in FIELDS)
METRICS = (
    "complete",
    "declared",
    "typed",
    "mode",
    "joint",
    "mode_joint",
    *STAGES,
    "ambiguous",
    "capped",
)


def feasible(levels):
    # Each matrix has one row per trained vector and one column per seam.
    out = {}
    for k in FIELDS:
        out["seam_" + k] = int(all(a[k].any(0).all() for a in levels))
        out["bundle_" + k] = int(all(a[k].all(1).any() for a in levels))
    choices = [np.flatnonzero(a["three"].all(1)).tolist() for a in levels]
    return out, choices


def labels(decoder, plan, bank, stitches):
    masks = {}
    seams = {}
    selected = {}
    for g, (k, vs, j) in enumerate(
        zip(decoder.keys, decoder.vocab, plan["picks"], strict=True)
    ):
        if j:
            if len(k) == 1:
                masks[k] = vs[j]
            else:
                seams[k] = vs[j]
                selected[k] = int(decoder.offsets[g] + j)
    order = defaultdict(list)
    for r, (p, q, bundle, i, j) in enumerate(named_keys(masks, seams, stitches)):
        (pos,) = [t for t, (x, y, _) in enumerate(bundle) if (x, y) == (i, j)]
        order[selected[p, q]].append((r, pos))
    if set(order) != set(selected.values()):
        raise ValueError("Missing bundle")
    result = []
    for h, ix in order.items():
        opts = []
        for types, logs, _ in bank[h]:
            if sorted(t for _, t in ix) != list(range(len(types))):
                raise ValueError("Changed vector length")
            opts.append(
                [
                    emit((types[t] - 2 if types[t] > 4 else types[t], logs[t]), 0)
                    for _, t in ix
                ]
            )
        result.append((h, [i for i, _ in ix], opts))
    return result


def test_options(obj, truth, links, groups):
    levels = []
    for _, indices, options in groups:
        check = {k: np.zeros((len(options), len(indices)), dtype=bool) for k in FIELDS}
        for r, opt in enumerate(options):
            codes = [0] * len(links)
            for i, v in zip(indices, opt, strict=True):
                codes[i] = v
            ops = expand(obj, codes)
            for j, i in enumerate(indices):
                link = links[i]
                if link["stitch"] != i or link["source"] != "gt_match":
                    raise ValueError("Expected complete correspondence")
                ga, gb = link["gt"]
                kind, donor, value, length = truth[pair(ga, gb)]
                direction = tuple(obj["stitches"][i][int(tuple(ga) != donor)])
                ok = agreement(kind, value, length, ops[i], direction)
                for k in FIELDS:
                    check[k][r, j] = bool(ok.get(k, 0))
        levels.append(check)
    return levels


def options(groups, ok, n, priority):
    def lookup(codes):
        return tuple(opts.index([codes[i] for i in ix]) for _, ix, opts in groups)

    seen = set()
    for indices in itertools.chain(map(lookup, priority), itertools.product(*ok)):
        if len(seen) >= LIMIT:
            break
        if indices in seen or not all(
            j in allow for j, allow in zip(indices, ok, strict=True)
        ):
            continue
        seen.add(indices)
        codes = [None] * n
        for j, (_, ix, opts) in zip(indices, groups, strict=True):
            for i, code in zip(ix, opts[j], strict=True):
                if codes[i] is not None:
                    raise ValueError("Overlapping bundles")
                codes[i] = code
        if None in codes:
            raise ValueError("Unassigned seam")
        yield indices, codes


def analyze(decoder, bank, items, sig, ref, i):
    p, draw, old, verified, neutral, free = items
    if not (
        all(p["input"][k] == sig[k] for k in ("typed_draw", "typed_transfer", "draw"))
        and verified["input"]["typed_transfer"] == sig["typed_transfer"]
        and verified["input"]["neutral_grade"] == sig["neutral_grade"]
        and neutral["input"]["draw"] == sig["draw"]
    ):
        raise ValueError("Unpaired inputs")
    d = free["drawings"][free["owners"]["joint"]]["free"]["drawing"]
    obj = d["geometry"]
    stitches = obj["stitches"]
    links = neutral["proof"]["initial"]["correspondence"]
    truth = expected(*reference(ref))
    states = verified["scores"]
    stats = dict.fromkeys(METRICS, 0)
    stats.update(
        complete=states["typed"]["complete"],
        declared=neutral["scores"]["declared"]["joint"],
        typed=states["typed"]["full_rule"],
        mode=states["mode"]["full_rule"],
        joint=states["typed"]["joint"],
        mode_joint=states["mode"]["joint"],
    )

    def counts(codes):
        return score(truth, stitches, expand(obj, codes), links)["all"]

    for k in ("typed", "mode"):
        check = counts(old["rules"][k])
        if (check["complete"], check["full_rule"], check["three"]) != (
            stats["complete"],
            stats[k],
            states[k]["hits"],
        ):
            raise ValueError("Changed program or match")
    result = {
        "rank": i,
        "input": sig,
        "stats": stats,
        "repeated": int(len(p["donors"]) > 1),
        "programs": [],
    }
    if not stats["complete"]:
        if any(stats.values()):
            raise ValueError("Incomplete success")
        return result
    plan = draw["plans"]["joint"]
    groups = labels(decoder, plan, bank, stitches)
    levels = test_options(obj, truth, links, groups)
    flags, ok = feasible(levels)
    priority = [old["rules"][k] for k in ("typed", "mode")]
    for codes in priority:
        for _, indices, opts in groups:
            if [codes[t] for t in indices] not in opts:
                raise ValueError("Unknown prediction")
    count = math.prod(map(len, ok))
    stats.update(flags, ambiguous=int(count > 1), capped=int(count > LIMIT))
    result.update(count=count, valid_options=ok, bundles=[g[0] for g in groups])
    offsets = np.cumsum([0] + [max(1, len(v)) for v in bank])
    for indices, codes in options(groups, ok, len(stitches), priority):
        z = np.zeros(offsets[-1])
        for (h, _, _), j in zip(groups, indices, strict=True):
            z[offsets[h] + j] = 1
        item = attach(decoder, plan, bank, z)
        if (
            item["stitches"] != stitches
            or item["operations"] != codes
            or not counts(codes)["full_rule"]
        ):
            raise ValueError("Witness does not recover all requests")
        result["programs"].append(codes)
    if len(result["programs"]) != min(LIMIT, count) or any(
        bool(stats[k]) != (v in result["programs"])
        for k, v in zip(("typed", "mode"), priority, strict=True)
    ):
        raise ValueError("Incomplete capacity")
    return result


def tables(rows):
    out = []
    for tag in ("all", "complete", "declared", "repeated", "single"):
        g = [
            r
            for r in rows
            if tag == "all"
            or (tag in ("complete", "declared") and r["stats"][tag])
            or (
                tag in ("single", "repeated")
                and (tag == "repeated") == bool(r["repeated"])
            )
        ]
        out.append(
            {
                "support": tag,
                "n": len(g),
                **{k: sum(r["stats"][k] for r in g) for k in METRICS},
                "witnesses": sum(len(r["programs"]) for r in g),
            }
        )
    return {"program_capacity.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in SOURCES}
    a, b, _, _, c, _ = [v[0] for v in src.values()]
    fit = root / "typed_fit/all/done.json"
    if not (
        hashes["program_exchange"] == PRED
        and hashes["typed_verify"] == VERIFY
        and hashes["neutral_grade"] == CONTROL
        and hashes["typed_transfer"] == ORIGINAL
        and b["fit"] == digest(fit)
        and b["paired"] == c["paired"] == digest(paired / "paired.json")
        and c["refs"] == digest(refs)
    ):
        raise ValueError("Changed archive")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **c["helpers"],
            **signature(
                (*SOURCES.values(), "score_rule_recovery", "read_bundle_roles")
            ),
        },
        "sources": hashes,
        "plan": digest(Path("docs/program-capacity.md")),
    }
    out = root / "program_capacity"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        table = tables([checked(out, idx, j) for j in range(1, 501)])
        if stamp != prev or any(
            render(t) != (out / "all" / k).read_bytes()
            or render(t) != (Path("reports") / k).read_bytes()
            for k, t in table.items()
        ):
            raise ValueError("Different capacity")
        print("Verified program capacity")
        return
    m = read(fit)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    decoder = Decoder(keys, vocab)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(analyze(decoder, m["bank"], items, sig, truth[i - 1], i))
        if i % 50 == 0:
            print("checked", i, flush=True)
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    print(render(data["program_capacity.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
