"""Reject a change if any other predicted seam newly crosses the 3 mm tolerance."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from select_ease import POLICIES, transform
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def crossed(ops, before, after):
    return [
        j
        for j, (op, a, b) in enumerate(zip(ops, before, after, strict=True))
        if op[0] != "ease" and a <= 3 < b
    ]


def decide(z, codes, arm):
    start = z["solutions"]["program"]
    end = arm["solutions"]["gate"]
    if end == start or end["status"] != "ok" or start["status"] != "ok":
        return {"policy": "gate", "crossed": []}
    draft = z["free"]["geometry"]
    p = parse_output(compact(draft), "geometry")[0]
    rules = transform(codes, arm["confidence"], *POLICIES["gate"])
    ops = expand(draft, rules)
    errors = []
    for v in (start, end):
        q = restore(p, **v["step"])
        errors.append([residual(q, o) for o in ops])
    bad = crossed(ops, *errors)
    return {"policy": "zero" if bad else "gate", "crossed": bad}


def run(pred, draw, selected, out, first):
    part = "first" if first else "all"
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (selected, "select_ease"),
    ]
    meta, files = zip(*(inputs(z, part, m) for z, m in args), strict=True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[-1]["helpers"],
                **signature(tuple(m for _, m in args) + ("solve_local_seam_graph",)),
            },
            "selected": digest(selected / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    sealed = {}
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        p, d, s = [checked(z, h, i) for (z, _), h in zip(args, files, strict=True)]
        if (
            s["input"] != [h[f.name] for h in files[:2]]
            or d["input"] != files[0][f.name]
        ):
            raise ValueError("Unpaired")
        decisions = {
            m: decide(d["entries"][d["owners"][m]], p["pair"][m], s["arms"][m])
            for m in ARMS
        }
        record_json(
            f,
            {
                "rank": i,
                "source": stamp,
                "input": [h[f.name] for h in files],
                "decisions": decisions,
            },
        )
        sealed[f.name] = digest(f)
    finish(out, part, sealed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "draw", "selected", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
