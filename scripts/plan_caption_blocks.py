"""Apply a description edit only where the two text-free plans agree."""

import argparse
import json
from pathlib import Path

from audit_port_exchanges import options
from boundary_bundles import compile_actions
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from port_exchanges import components, exchange, legal_actions, owners
from predict_stitch_program import digest, read
from propose_bundle_graphs import FIT
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SPEC = Path("docs/caption-blocks.md")
BASE = "ab5f238be27f2d3529bfbc172c938385d4faafc0042fd15cc6ff5f28814b5ab0"
EDITS = ("graph", "fine", "wrong")


def sparse(vocab, plan):
    d = {
        k: opts[j]
        for (k, opts), j in zip(vocab.items(), plan["picks"], strict=True)
        if j
    }
    if compile_actions(d) != plan["actions"]:
        raise ValueError("Unverified input")
    return d


def value(d, k):
    return int(bool(d.get(k))) if len(k) == 1 else len(d.get(k, ()))


def blocks(j, c, s):
    records = []
    for keys in components(j, c, owners(j), owners(c)):
        changed = [k for k in keys if value(j, k) != value(c, k)]
        full = all(j.get(k, ()) == s.get(k, ()) for k in keys)
        agree = all(value(j, k) == value(s, k) for k in changed)
        records.append(
            {
                "keys": keys,
                "structural": bool(changed),
                "fine": full,
                "graph": agree if changed else full,
            }
        )
    return records


def apply(j, c, parts, kind):
    keys = [k for b in parts if b[kind] for k in b["keys"]]
    v = exchange(j, c, keys)
    owners(v)
    seq = legal_actions(v)
    return {
        "actions": seq or compile_actions(j),
        "accepted": sum(b[kind] for b in parts),
        "candidates": len(parts),
        "fallback": int(seq is None),
        "imported": [] if seq is None else keys,
    }


def edit(plans, vocab, available):
    j = sparse(vocab, plans["joint"])
    result = {}
    for k in EDITS:
        src = "shift" if k == "wrong" else "caption"
        missing = any("actions" not in plans[m] for m in ("silent", src))
        if missing or not available:
            result[k] = {
                "actions": plans["joint"]["actions"],
                "accepted": 0,
                "candidates": 0,
                "fallback": int(missing),
                "imported": [],
            }
        else:
            s = sparse(vocab, plans["silent"])
            c = sparse(vocab, plans[src])
            result[k] = apply(j, c, blocks(j, c, s), "fine" if k == "fine" else "graph")
    return result


def study(root):
    fit = root.parent / "fit/all/done.json"
    p = root / "silent_plans"
    m, f = inputs(p, "all", "plan_silent_caption")
    if not (digest(fit) == FIT and digest(p / "all/done.json") == BASE):
        raise ValueError("Wrong archived inputs")
    return p, m, f, options(read(fit))


def run(root, first, replay):
    private(root)
    out = root / "caption_blocks"
    p, m, f, vocab = study(root)
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "port_exchanges",
                    "boundary_bundles",
                    "audit_port_exchanges",
                    "plan_silent_caption",
                    "anonymous_pattern",
                )
            ),
        },
        "base": BASE,
        "spec": digest(SPEC),
        "paired": m["paired"],
        "fit": FIT,
    }
    if replay:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Protocol changed")
    rows = []
    for i in PILOT if first else range(1, 501):
        r = checked(p, f, i)
        d = edit(r["plans"], vocab, r["available"])
        row = {"rank": i, "input": f[f"case_{i:03d}.json"], "plans": d}
        if replay and checked(out, idx, i) != json.loads(
            compact({**row, "source": digest(out / "protocol.json")})
        ):
            raise ValueError("Changed decisions")
        rows.append(row)
    if not replay:
        seal(out, meta, rows, first)
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
