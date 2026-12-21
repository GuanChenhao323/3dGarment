"""Blind paired placement trials under each of the three generated rule sets."""

import argparse
import json
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from minimum_seam_radius import isolated
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import check_position_archives as old
from experiments.structure import evaluate_walk as base
from experiments.structure import turning_seams as solver
from sewable.gen.stitch_program import compact, expand

STUDY = "turning_seams"
RULES = ("program", "mode", "equal")
METHODS = ("fixed", "turn")
SPEC = Path("docs/turning-seams.md")


def archives(root, paired):
    prev = old.verify(root / old.grade.STUDY / "draw", old.grade.DRAW)
    extra = old.verify(root / old.study.STUDY / "draw", old.extra.DRAW)
    if read(prev[0] / "protocol.json") != old.draw.protocol(paired) or read(
        extra[0] / "protocol.json"
    ) != old.study.stamp(paired):
        raise ValueError("Different drawing protocol")
    return prev, extra


def protocol(paired):
    return {
        "code": digest(Path(__file__)),
        "solver": digest(Path(solver.__file__)),
        "spec": digest(SPEC),
        "original": old.grade.DRAW,
        "extra": old.extra.DRAW,
        "stamp": old.study.stamp(paired),
        "helpers": signature(
            (
                "shared_lengths",
                "free_boundary_lengths",
                "minimum_seam_radius",
                "guard_cut_geometry",
            )
        ),
    }


def source(src, i):
    a, b = [checked(*s, i) for s in src]
    key = f"case_{i:03d}.json"
    name = b["owners"]["partners"]
    return {**a["outputs"], **b["outputs"]}[name], [s[1][key] for s in src]


def solve(p, ops, saved):
    if saved["status"] != "ok":
        return {"status": "failed"}
    q = restore(p, **saved["step"])
    if all(solver.residual(q, o) <= 3 for o in ops):
        return {"status": "satisfied"}
    if isolated(p, ops, 10.0)[0]:
        return {"status": "blocked"}
    return {
        "status": "tried",
        **{m: solver.candidate(p, ops, m == "turn") for m in METHODS},
    }


def rows(root, paired, ids):
    src = archives(root, paired)
    for i in ids:
        d, links = source(src, i)
        if d["drawing"]["status"] != "ok":
            raise ValueError("Unexpected raw rejection")
        g = d["drawing"]["geometry"]
        p = parse_output(compact(g), "geometry")[0]
        cache = {}
        actions = {}
        for k in RULES:
            codes = d["rules"][k]
            ops = sorted(expand(g, codes), key=lambda op: sorted(op[1:3]))
            key = compact([ops, d["solutions"][k]])
            if key not in cache:
                cache[key] = solve(p, ops, d["solutions"][k])
            actions[k] = cache[key]
        yield {"rank": i, "input": links, "trials": actions}


def run(root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(root, paired, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files, {})
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
