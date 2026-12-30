"""Blindly veto unsupported roles at disputed Program stitches."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import fit_stitch_address_table as fit
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW, archive, solve
from predict_stitch_program import digest, read
from project_agreed_values import get
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

PLAN = Path("docs/role-support.md")


def histogram(data, folder, part):
    tables = fit.load(data, folder, part)
    proof = read(folder / part / "done.json")
    bank = [defaultdict(lambda: [0] * 5) for _ in tables]
    n = 0
    for row in islice(fit.records(data / "program.train.jsonl"), proof["rows"]):
        if row["split"] != "train":
            raise ValueError("Unexpected split")
        g = json.loads(fit.target_of(row))
        for (side, keys, rev, tie), op in zip(
            fit.addresses(g), g["relations"], strict=True
        ):
            c = fit.declaration(op)[0]
            for j, key in enumerate(keys):
                if j == 2 and tie:
                    continue
                flip = side ^ (rev if j == 2 else 0)
                bank[j][key][fit.swap(c) if flip else c] += 1
            n += 1
    if n != proof["seams"]:
        raise ValueError("Training count drift")
    for level, votes in zip(bank, tables, strict=True):
        if level.keys() != votes.keys() or any(
            h.index(max(h)) != votes[k][1][0] for k, h in level.items()
        ):
            raise ValueError("Role table drift")
    print("verified", part, n, list(map(len, bank)), flush=True)
    return tables, bank


def role(op):
    if op[0] == "seam_equal":
        return 0
    return {"ease": 1, "gather": 3}[op[0]] + int(tuple(op[1]) != pair(*op[1:3])[0])


def lookup(addr, bank):
    _, keys, rev, tie = addr
    for j, (k, level) in enumerate(zip(keys, bank, strict=True)):
        if k in level and not (j == 2 and tie):
            return j, level[k], j == 2 and rev
    return 3, None, False


def masks(disputes):
    flags = [r["support"] == 0 for r in disputes]
    mid = len(flags) // 2
    return {
        k: [d["pos"] for d, b in zip(disputes, bits, strict=True) if b]
        for k, bits in (("supported", flags), ("shift", flags[mid:] + flags[:mid]))
    }


def decide(g, proc, emit, bank):
    slots = {
        pair(a, b): addr
        for (a, b, _), addr in zip(g["stitches"], fit.addresses(g), strict=True)
    }
    disputes = []
    if [pair(*op[1:3]) for op in proc] != sorted(slots):
        raise ValueError("Wrong order")
    for i, (p, e) in enumerate(zip(proc, emit, strict=True)):
        key = pair(*p[1:3])
        if key != pair(*e[1:3]):
            raise ValueError("Different addresses")
        j, h, rev = lookup(slots[key], bank)
        a, b = role(p), role(e)
        c, d = (fit.swap(a), fit.swap(b)) if rev else (a, b)
        if c != (h.index(max(h)) if h else 0):
            raise ValueError("Donor drift")
        if a != b:
            disputes.append(
                {
                    "pos": i,
                    "procedure": a,
                    "emitted": b,
                    "level": j,
                    "support": h[d] if h else None,
                }
            )
    return disputes


def combine(p, e, mask):
    use = set(mask)
    if len(use) != len(mask) or not use.issubset(range(len(p))):
        raise ValueError("Invalid mask")
    return [a if i in use else b for i, (a, b) in enumerate(zip(p, e, strict=True))]


def choose(item, text, tables, bank, pilot):
    if "invalid" in item:
        return {"disputes": [], "changes": masks([]), "use": {}, "solutions": {}}
    g = json.loads(text)
    g.pop("relations")
    codes, counts = fit.predict(g, tables)
    proc = get(item, "procedure")["operations"]
    emit = get(item, "emitted")["operations"]
    replay = sorted(expand(g, codes["procedure"]), key=lambda r: pair(*r[1:3]))
    p, raw, _ = parse_output(text, "program")
    if (
        counts != item["coverage"]
        or compact(replay) != compact(proc)
        or compact(raw) != compact(emit)
    ):
        raise ValueError("Original policies differ")
    if pilot and solve(p, emit) != get(item, "emitted"):
        raise ValueError("Pilot solve drift")
    disputes = decide(g, proc, emit, bank)
    changes = masks(disputes)
    memo = {
        compact(get(item, k)["operations"]): k
        for k in ("equal", "length", "procedure", "emitted")
    }
    use = {}
    solutions = {}
    for k, mask in changes.items():
        ops = combine(proc, emit, mask)
        token = compact(ops)
        if token not in memo:
            memo[token] = k
            solutions[k] = solve(p, ops)
        use[k] = memo[token]
    return {
        "disputes": disputes,
        "changes": changes,
        "use": use,
        "solutions": solutions,
    }


def run(val, draw, root, first):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Unexpected predictions")
    folder = draw.parents[2] / "fit"
    if digest(folder / "all/done.json") != read(draw / "protocol.json")["fit"]:
        raise ValueError("Wrong fit")
    histogram(val.parent / "paired", folder, "first")
    tables, bank = histogram(val.parent / "paired", folder, "all")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "draw": DRAW,
        "seal": seal,
        "helpers": signature(
            (
                "fit_stitch_address_table",
                "project_agreed_values",
                "paired_program_peers",
                "solve_local_seam_graph",
                "score_stitch_program",
                "project_stitch_addresses",
                "draw_port_stream",
            )
        ),
    }

    def one(i, name):
        d = checked(draw, idx, i)
        if cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Mismatched designs")
        return {
            "input": idx[name],
            **choose(
                d["drawings"]["program"], texts["program"][i - 1], tables, bank, i <= 8
            ),
        }

    out = root / "role_support"
    rows = archive(out, stamp, first, one)

    print(
        "disputed, overridden, different masks, fresh solves",
        sum(len(r["disputes"]) for r in rows),
        sum(len(r["changes"]["supported"]) for r in rows),
        sum(r["changes"]["supported"] != r["changes"]["shift"] for r in rows),
        sum(len(r["solutions"]) for r in rows),
    )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
