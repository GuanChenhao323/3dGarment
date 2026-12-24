"""Replay the Free control through both slots on eight images without writing predictions."""

import sys
from pathlib import Path

import torch

from experiments.structure import grade_sewn_spacing as g

d = g.src
old = g.old


def arcs(root, tab):
    return [(root / k, old.bind(root / k, h)) for k, h in tab.items()]


def cases(arc, i):
    return (
        [old.checked(p, idx, i) for p, idx in arc],
        [idx[f"case_{i:03d}.json"] for p, idx in arc],
    )


@torch.no_grad()
def replay(args, root, paired, refs):
    if [old.digest(p / "done.json") for p in args[3:]] != old.read(
        root / d.src.STUDY / "protocol.json"
    )["weights"]:
        raise ValueError("Weight mismatch")
    a = arcs(root, d.ARCHIVES)
    b = arcs(root, {**g.BASE, **g.SUPPORT})
    ctx = d.model.context(*args, paired)
    controls = {k: ctx[4]["free"] for k in d.fit_frame.MODES}
    pilot = []
    for i in range(1, 9):
        (dec, plan, raw), sig = cases(a, i)
        if not (dec["input"][:2] == sig[1:] and raw["input"] == sig[1]):
            raise ValueError("Control replay drift")
        z = d.draw(
            ctx,
            controls,
            i,
            plan["plans"]["joint"]["actions"],
            raw["drawings"][raw["owners"]["joint"]],
            dec,
            True,
        )
        pilot.append({**z, "input": sig})
    print("eight matched control draws", flush=True)
    cohort = old.cohort(paired, refs)
    hits = 0
    for i, r in enumerate(pilot, 1):
        items, sig = cases(b, i)
        items = [r] + items
        sig = [None] + sig
        z = g.grade(items[:5], sig[:5], cohort[i - 1], True)
        if not (all(s == z["scores"]["free"] for s in z["scores"].values())):
            raise ValueError("Control replay drift")
        loc, archive = items[5:]
        if not (
            loc["input"][0] == sig[3]
            and archive["input"][1] == sig[5]
            and archive["input"][0] == sig[3]
        ):
            raise ValueError("Control replay drift")
        v = g.locations(items, loc, archive, g.reference(cohort[i - 1])[0], z["scores"])
        if not (all(s == v["free"] for s in v.values())):
            raise ValueError("Control replay drift")
        hits += bool(v)
    print("eight matched full score vectors. fixed maps", hits, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 12:
        raise SystemExit("Supply the ten generation paths and the validation reference")
    *args, root, paired, refs = map(Path, sys.argv[1:])
    replay(args, root, paired, refs)
