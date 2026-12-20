"""Generate unadjusted Free coordinates and apply identical projection settings."""

import argparse
import json
from pathlib import Path

import draw_panel_vectors as vectors_lib
import torch
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, read, record_json
from run_free_boundary import attempt
from score_anonymous_beam import shape
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone
from train_panel_vectors import load as control

from experiments.structure import evaluate_walk as base
from experiments.structure import free_positions as study
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/free-position-drawings.md")
GEN = "89ac491b22d0d5667845ef509354896a39e48d3ac9f548cbeac936ec908b41b4"
ORIGINAL = "24d238b18344daee8047b60ce52be5f70ad743aeea3dcd309dcb84c263e01ba2"
PROJECTIONS = ("equal", "mode", "program")
INPUTS = ("source", "roles")


def protocol(paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": study.protocol(paired),
        "generation": GEN,
        "drawing": ORIGINAL,
        "helpers": signature(
            (
                "draw_panel_vectors",
                "draw_prefix_beam",
                "predict_receiver",
                "train_pair_readout",
                "train_panel_vectors",
                "run_free_boundary",
                "score_stitch_program",
                "solve_local_seam_graph",
                "predict_stitch_vertex",
                "stitch_topology",
                "score_anonymous_beam",
            )
        ),
    }


def archives(root, paired):
    first = root / study.previous.study.STUDY / "execute"
    new = root / study.STUDY / "execute"
    if read(new / "protocol.json") != study.protocol(paired):
        raise ValueError("Layout protocol drift")
    return [
        (first, study.prior.check(first, study.previous.GEN)),
        (new, study.prior.check(new, GEN)),
    ]


def plans(files, i):
    original, layout = [checked(path, names, i) for path, names in files]
    if layout["input"] != files[0][1][f"case_{i:03d}.json"]:
        raise ValueError("Source drift")
    p = original["plans"]["neighbor"]
    return {"source": p, **layout["plans"]}


def solve(d, codes):
    if d["status"] != "ok":
        return {"drawing": d, "rejection": d["status"]}
    obj = d["geometry"]
    pattern = parse_output(compact(obj), "geometry")[0]
    cache = {}
    solutions = {}
    for m, r in codes.items():
        k = compact(r)
        if k not in cache:
            ops = sorted(expand(obj, r), key=lambda op: sorted(op[1:3]))
            cache[k] = attempt(pattern, ops, True, True)
        solutions[m] = cache[k]
    return {"drawing": d, "rules": codes, "solutions": solutions}


def generate(ctx, i, seq, codes, test):
    net, x, cls, rec, vec = ctx
    image = x[i - 1 : i]
    orig = render_choice(net, image, cls, rec, seq, i, 1.1)["drawing"]
    d = orig
    if orig["status"] == "ok":
        # The shared wrapper validates ratios for the other, linked heads.
        # Call only the unlinked head here. It ignores the ratio argument.
        h, k, v = vectors_lib.encode(
            net, image, vectors_lib.trajectory(seq)[None], torch.tensor([len(seq)])
        )
        (base_values, sides), _, mask = vectors_lib.states(h[0], k[0], v[0], seq, cls)
        features = vectors_lib.combine(base_values, sides, "paired")
        idx, nxt, *_ = vectors_lib.links(seq)
        a = idx[:, :2].flatten()
        edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
        kind = k[0].argmax(1)
        controls = 60 * v[0, a, 2:6].sinh()
        top = vectors_lib.topology(vectors_lib.sizes(seq), edges, len(features))

        def free(ops):
            ratio = torch.ones(len(ops), 2)
            for j, op in enumerate(ops):
                if op:
                    typ, donor, value = op
                    ratio[j, donor] = value if typ == "gather" else 1 + value
            xy = vec["free"](features, edges, kind[a], controls, ratio, False, top)[0]
            if not torch.isfinite(xy).all():
                raise ValueError("Invalid vertices")
            return vectors_lib.redraw(
                orig["geometry"], seq, kind.tolist(), v[0], mask, (xy / 120).asinh()
            )

        d = free(codes["equal"])
        if test and (
            d != free(codes["program"])
            or d
            != proposals(net, image, seq, vec, cls, orig, codes["equal"])["free"][
                "drawing"
            ]
        ):
            raise ValueError("Free coordinates changed")
        if d["status"] == "ok" and structure(d["geometry"]) != shape(seq):
            raise ValueError("Drawing changed stitching")
    return solve(d, codes)


@torch.no_grad()
def run(features, data, serial, plain, root, paired, relations, fit, vectors, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    files = archives(root, paired)
    frozen = root / "draw/protocol.json"
    if digest(frozen) != ORIGINAL or read(frozen)["weights"][:4] != [
        digest(p / "done.json") for p in (plain, relations, fit, vectors)
    ]:
        raise ValueError("Unrecognized drawing weights")
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(vectors, cfg, plain, relations, fit)
    if short or small or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Different split")
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec)
    out = root / study.STUDY / "draw"
    out.mkdir(exist_ok=True)
    stamp = protocol(paired)
    part = "first" if first else "all"
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    saved = {}
    n = 0
    for i in PILOT if first else range(1, 501):
        items = plans(files, i)
        p = items["source"]
        codes = {
            "equal": [0] * len(p["operations"]),
            "mode": p["mode"],
            "program": p["operations"],
        }
        outputs = {}
        owners = {}
        seen = {}
        for m in INPUTS:
            seq = items[m]["actions"]
            if items[m]["operations"] != codes["program"] or study.ranked(
                study.named(items[m])
            ) != study.ranked(study.named(p)):
                raise ValueError("Instruction transfer mismatch")
            key = tuple(seq)
            if key not in seen:
                seen[key] = m
                outputs[m] = generate(ctx, i, seq, codes, i in PILOT)
                n += 1
            owners[m] = seen[key]
        f = out / f"case_{i:03d}.json"
        rec = json.loads(
            compact(
                {
                    "rank": i,
                    "owners": owners,
                    "outputs": outputs,
                    "input": files[1][1][f.name],
                    "source": digest(out / "protocol.json"),
                }
            )
        )
        if not first and i in PILOT:
            if read(f) != rec:
                raise ValueError("Pilot drift")
        else:
            record_json(f, rec)
        saved[f.name] = digest(f)
        if i % 100 == 0:
            print(i, n, flush=True)
    finish(out, part, saved, {})
    print(part, n, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "root",
        "paired",
        "relations",
        "fit",
        "vectors",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
