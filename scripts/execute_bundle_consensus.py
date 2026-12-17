"""Apply the same ease fallback and projection to every construction policy."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from construct_bundle_consensus import ARMS, PLAN
from draw_port_stream import checked
from draw_typed_construction import execute
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from site_choice import STAMP

from sewable.gen.stitch_program import compact, expand

FILES = {
    "bundle_consensus": "construct_bundle_consensus",
    "typed_construction": "draw_typed_construction",
}
STUDY = Path("docs/consensus-projection.md")
DRAFT = "d4fbd5804c2a10611087aebfadf60e2193d3f8a6b0905ea2dfbd582e064f7932"


def restore(rules, typed):
    if any(u and u[0] != "gather" for u in rules):
        raise ValueError("Unexpected construction operand")
    return [
        u or (v if v and v[0] == "ease" else 0)
        for u, v in zip(rules, typed, strict=True)
    ]


def project(row, old):
    cache = {
        compact([e["drawing"], e["rules"]]): e["solution"]
        for e in old["entries"].values()
    }
    typed = old["entries"][old["owners"]["no_ease"]]
    computed = 0
    entries = {}
    owners = {}
    seen = {}
    for k in ARMS:
        start = row["entries"][row["owners"][k]]
        d = start["drawing"]
        r = restore(row["rules"][k], typed["rules"])
        if d["status"] == "ok":
            expand(d["geometry"], r)
        key = compact([d, r])
        if key not in cache:
            cache[key] = execute(d, r)
            computed += 1
        owner = seen.setdefault(key, k)
        owners[k] = owner
        item = {"drawing": d, "rules": r, "solution": cache[key], "goal": start["goal"]}
        if k == "no_ease" and item != typed:
            raise ValueError("Changed Typed replay")
        if owner == k:
            entries[k] = item
    return {"entries": entries, "owners": owners, "computed": computed}


def run(root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["bundle_consensus"][0]
    if not (
        h["bundle_consensus"] == DRAFT
        and h["typed_construction"] == STAMP == m["sources"]["typed_construction"]
        and m["plan"] == digest(PLAN)
    ):
        raise ValueError("Different source")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(STUDY),
        "sources": h,
        "paired": m["paired"],
        "helpers": {**m["helpers"], **signature(tuple(FILES.values()))},
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if a["input"]["typed_construction"] != sig["typed_construction"]:
            raise ValueError("Different image")
        rows.append({"rank": i, "input": sig, **project(a, b)})
        if i % 50 == 0:
            print("projected", i, flush=True)
    seal(root / "consensus_projection", stamp, rows, first)
    print("new solves", sum(r["computed"] for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
