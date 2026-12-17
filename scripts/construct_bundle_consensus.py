"""Construct panels from agreement across three independently predicted length requests."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import torch
from anonymous_pattern import plan
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_cone import (
    construct,
    encode,
    links,
    redraw,
    sizes,
    targets,
    topology,
    trajectory,
)
from draw_port_stream import checked
from marginal_draw import seal
from paired_endpoint import DEVELOPMENT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import FIT
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import predictions
from site_choice import FILES, STAMP
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

PLAN = Path("docs/bundle-consensus.md")
ARMS = ("separate", "no_ease", "program", "single", "measured", "rotated", "geometry")
VALIDATION = "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"


def group(sizes, edges):
    bundles = defaultdict(list)
    used = set()
    for j, (a, b) in enumerate(edges):
        if (
            a == b
            or a in used
            or b in used
            or not all(0 <= i < sizes[k] for k, i in (a, b))
        ):
            raise ValueError("Non-unique port")
        used.update((a, b))
        u, v = pair(a, b)
        bundles[u[0], v[0]].append(((u, v), j, a != u))
    return {
        (p, sizes[p], q, sizes[q], tuple(sorted(t[0] for t in items))): items
        for (p, q), items in bundles.items()
    }


def ratio(a, b):
    if min(a, b) <= 0 or not all(map(math.isfinite, (a, b))):
        raise ValueError("Degenerate lengths")
    magnitude = max(a, b) / min(a, b)
    return 0 if magnitude < 1.10 else ["gather", int(a < b), min(magnitude, 3.0)]


def orient(rule, swapped):
    if not rule or rule[0] != "gather":
        return 0
    if rule[1] not in (0, 1) or not math.isfinite(rule[2]) or rule[2] < 1.1:
        raise ValueError("Bad ratio or side")
    return ["gather", rule[1] ^ int(swapped), rule[2]]


def decode_aux(text, arm):
    try:
        p, ops, issue = parse_output(text, arm)
        if issue or p.meta.get("rejected"):
            return None
        groups = group(
            {k: len(panel.edges) for k, panel in p.panels.items()},
            [(tuple(s.a), tuple(s.b)) for s in p.stitches],
        )
    except ERRORS:
        return None
    mapping = {pair(*op[1:3]): op for op in ops or []}
    out = {}
    for k, items in groups.items():
        val = {}
        for ends, _, _ in items:
            _, b = ends
            lengths = [p.edge(t).length() for t in ends]
            if min(lengths) <= 0:
                break
            measured = ratio(*lengths)
            code = 0
            if arm == "program":
                op = mapping[ends]
                if op[0] == "gather":
                    code = ["gather", int(tuple(op[1]) == b), op[3]]
                    if code[2] < 1.10:
                        break
            val[ends] = (code, measured)
        else:
            out[k] = val
    return out


def rotated(aux):
    per = defaultdict(list)
    for i, row in enumerate(aux):
        for k in row or {}:
            per[k].append(i)
    return {
        (i, k): ids[(j + len(ids) // 2) % len(ids)]
        for k, ids in per.items()
        if len(ids) > 1
        for j, i in enumerate(ids)
    }


def medoid(goals):
    if len(goals) != 3:
        raise ValueError("Need three alternatives")
    d = [math.dist(goals[i], goals[(i + 1) % 3]) for i in range(3)]
    costs = [d[j] + d[j - 1] for j in range(3)]
    return next(j for j, x in enumerate(costs) if x <= min(costs) + 1e-9)


def choices(i, before, groups, initial, aux, permutation):
    codes = {k: [orient(t, False) for t in initial[k]] for k in ARMS[:2]}
    for k in ARMS[2:]:
        codes[k] = list(codes["separate"])
    pg = aux["program"][i]
    geom = aux["geometry"][i]
    support = []
    for k, items in groups.items():
        alt = permutation.get((i, k))
        jlist = [j for _, j, _ in items]
        available = geom is not None and k in geom
        selected = {}
        for method, src, col in (
            ("program", pg, 0),
            ("measured", pg, 1),
            ("rotated", aux["program"][alt] if alt is not None else None, 0),
            ("geometry", geom, 1),
        ):
            if not (available if method == "geometry" else alt is not None):
                continue
            third = [orient(src[k][e][col], swap) for e, _, swap in items]
            options = [[codes[m][j] for j in jlist] for m in ARMS[:2]] + [third]
            goals = [targets(before[jlist], option).tolist() for option in options]
            winner = medoid([[v for x in seq for v in x] for seq in goals])
            selected[method] = {"third": third, "winner": winner}
            for u, j in enumerate(jlist):
                codes[method][j] = options[winner][u]
                if method == "program":
                    t = medoid([v[u] for v in goals])
                    codes["single"][j] = options[t][u]
        support.append(
            {
                "ids": jlist,
                "rotation": None if alt is None else alt + 1,
                "program": bool(pg and k in pg),
                "geometry": available,
                "choices": selected,
            }
        )
    return codes, support


def generate(net, image, v, b, old, fit, i, aux, permutation):
    t = v["actions"]
    entry = b["drawings"][b["owners"]["joint"]]
    draft = entry["free"]
    d = draft["drawing"]
    if d["status"] != "ok":
        raise ValueError("Missing original")
    # Rebuild the original pre-closure vectors exactly as in draw_cone.generate.
    _, k, field = encode(net, image, trajectory(t)[None], torch.tensor([len(t)]))
    idx, nxt, _, _, _, mask = links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    kind = k[0].argmax(1)
    controls = 60 * field[0, a, 2:6].sinh()
    base = torch.tensor(draft["start"])
    vec = torch.tensor(draft["vectors"])
    before = torch.tensor(draft["before"])
    top = topology(sizes(t), edges, len(base))

    def draw(goal):
        xy = construct(vec, base, edges, kind[a], controls, goal, top)
        return redraw(
            d["geometry"], t, kind.tolist(), field[0], mask, (xy / 120).asinh()
        )

    if draw(before) != d:
        raise ValueError("Changed Free")

    names, pairs, _ = plan(t)
    slots = {}
    for key, vocab, j in zip(fit["keys"], fit["vocab"], v["picks"], strict=True):
        if len(key) == 1 and j:
            slots[key[0]] = len(vocab[j])
    mapping = dict(zip(names, sorted(slots), strict=True))
    if pairs != d["geometry"]["stitches"] or any(
        slots[mapping[p["name"]]] != len(p["edges"]) for p in d["geometry"]["panels"]
    ):
        raise ValueError("Address mismatch")
    groups = group(
        slots, [((mapping[p], a), (mapping[q], b)) for (p, a), (q, b), _ in pairs]
    )
    prev = {k: old["entries"][old["owners"][k]] for k in ARMS[:2]}
    codes, support = choices(
        i, before, groups, {k: v["rules"] for k, v in prev.items()}, aux, permutation
    )
    entries = {}
    owners = {}
    seen = {}
    for k, rules in codes.items():
        goal = targets(before, rules)
        owner = seen.setdefault(compact(goal.tolist()), k)
        owners[k] = owner
        if owner == k:
            entries[k] = {"drawing": draw(goal), "goal": goal.tolist()}
        if k in prev and any(prev[k][a] != b for a, b in entries[owner].items()):
            raise ValueError("Control drift")
    return {
        "entries": entries,
        "owners": owners,
        "rules": codes,
        "support": support,
        "valid": {k: int(val[i] is not None) for k, val in aux.items()},
    }


@torch.no_grad()
def run(features, data, serial, plain, validation, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    info, text = predictions(validation)
    path = root.parent / "fit/all/done.json"
    if (
        digest(path) != FIT
        or digest(paired / "paired.json") != VALIDATION
        or cfg["paired"] != VALIDATION
        or info["source"] != read(paired / "paired.json")["val"]["geometry"]["sha256"]
    ):
        raise ValueError("Changed image order")
    fit = read(path)
    aux = {k: [decode_aux(t, k) for t in text[k]] for k in ("geometry", "program")}
    permutation = rotated(aux["program"])
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["typed_construction"][0]
    if not (
        len(x) == 500
        and h["typed_construction"] == STAMP
        and all(h[k] == m["sources"][k] for k in ("draw", "plans"))
        and cfg["paired"] == m["paired"]
    ):
        raise ValueError("Source drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "fit": FIT,
        "validation": DEVELOPMENT,
        "sources": h,
        "paired": m["paired"],
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "site_choice",
                    "select_by_draft",
                    "paired_endpoint",
                    "score_stitch_program",
                    "compare_visible_repairs",
                    "anonymous_pattern",
                )
            ),
        },
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        old, b, p = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            old["input"]["draw"] != sig["draw"]
            or old["input"]["plans"] != b["input"]
            or b["input"] != sig["plans"]
        ):
            raise ValueError("Wrong image")
        r = generate(
            net, x[i - 1 : i], p["plans"]["joint"], b, old, fit, i - 1, aux, permutation
        )
        rows.append({"rank": i, "input": sig, **r})
        if i % 50 == 0:
            print("constructed", i, flush=True)
    seal(root / "bundle_consensus", stamp, rows, first)
    print("sealed", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "validation", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
