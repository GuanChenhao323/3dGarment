"""Optimize the same image and description scores before and after restricting the menu."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_caption_blocks import BASE, sparse, study
from plan_conditional_links import PILOT, private
from plan_silent_caption import OLD
from port_exchanges import components, legal_actions, owners
from predict_stitch_program import digest
from propose_bundle_graphs import Search
from seam_fragments import signature

SPEC = Path("docs/paired-menus.md")
METHODS = ("restricted", "open", "silentopen")


def restricted(j, c, keys, gain):
    diff = components(j, c, owners(j), owners(c))
    index = {k: i for i, k in enumerate(keys)}
    ids = [[index[k] for k in b] for b in diff]
    score = [float(gain[parts].sum()) for parts in ids]
    mask = sum(1 << i for i, v in enumerate(score) if v > 0)

    def candidate(bits):
        take = {k for i, b in enumerate(diff) if bits >> i & 1 for k in b}
        d = {k: (c if k in take else j).get(k, ()) for k in keys}
        return [index[k] for k in sorted(take)], legal_actions(d)

    changed, seq = candidate(mask)
    limited = 0
    if seq is None:
        if len(diff) > 16:
            limited = 1
            changed, seq = candidate(0)
        else:

            def total(b):
                return sum(x for i, x in enumerate(score) if b >> i & 1)

            for b in sorted(range(1 << len(diff)), key=total, reverse=True):
                changed, seq = candidate(b)
                if seq is not None:
                    break
    if seq is None:
        raise ValueError("Infeasible parents")
    return changed, seq, limited


def choose(search, vocab, src, old):
    plans = src["plans"]
    j, c = plans["joint"], plans["caption"]
    a, b = [search.offsets[:-1] + q["picks"] for q in (j, c)]
    x = np.asarray(src["joint"])
    z = (x + np.asarray(old["logits"]["caption"])) * 0.5
    silent = (x + np.asarray(src["silent"])) * 0.5
    changed, seq, limit = restricted(
        sparse(vocab, j), sparse(vocab, c), search.keys, z[b] - z[a]
    )
    ids = a.copy()
    ids[changed] = b[changed]
    r = search.unpack(ids, *search.costs(z))
    if (
        seq != r["actions"]
        or not limit
        and z[ids].sum() + 1e-5 < max(z[a].sum(), z[b].sum())
    ):
        raise ValueError("Restricted optimum")
    r["limited"] = limit
    v = search.decode(z)["joint"]
    if not src["available"] and not np.array_equal(z, silent):
        raise ValueError("Missing caption drift")
    u = search.decode(silent)["joint"] if src["available"] else v
    for q, y in ((v, z), (u, silent)):
        if "actions" not in q:
            continue
        t = search.offsets[:-1] + q["picks"]
        check = search.unpack(t, *search.costs(y))
        if check["actions"] != q["actions"] or abs(check["fine"] - q["regret"]) > 1e-5:
            raise ValueError("Invalid optimizer result")
    if "actions" in v:
        h = search.offsets[:-1] + v["picks"]
        advantage = float(z[h].sum() - z[ids].sum())
        outside = int(((h != a) & (h != b)).sum())
        if advantage < -1.0e-5 or (not outside and advantage > 1.0e-5 and not limit):
            raise ValueError("Score reversal")
    else:
        advantage = None
        outside = 0
    return {
        "plans": {"restricted": r, "open": v, "silentopen": u},
        "advantage": advantage,
        "outside": outside,
    }


def run(root, first, replay):
    private(root)
    p, m, f, vocab = study(root)
    q = root / "caption_topology_plans"
    _, g = inputs(q, "all", "decode_caption_topology")
    if digest(q / "all/done.json") != OLD:
        raise ValueError("Changed parent")
    out = root / "paired_menus"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "plan_caption_blocks",
                    "plan_silent_caption",
                    "audit_port_exchanges",
                    "port_exchanges",
                    "anonymous_pattern",
                    "boundary_bundles",
                )
            ),
        },
        "spec": digest(SPEC),
        "paired": m["paired"],
        "sources": [BASE, OLD],
    }
    if replay:
        before, idx = inputs(out, "all", Path(__file__).stem)
        if before != meta:
            raise ValueError("Protocol drift")
    search = Search(list(vocab), list(vocab.values()))
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src = checked(p, f, i)
        old = checked(q, g, i)
        if src["input"] != g[name] or src["available"] != old["available"]:
            raise ValueError("Changed case")
        row = dict(rank=i, input=[f[name], g[name]], **choose(search, vocab, src, old))
        if replay and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed result")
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
