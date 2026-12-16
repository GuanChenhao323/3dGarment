"""Decode predicted loops in one coupled space, before accessing validation references."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from simultaneous_closure import decode

from sewable.gen.stitch_program import compact

ARMS = ("equal", "separate", "coupled", "measured")


def previous(method, s, c):
    block = c if method == "equal" else s["paths"]["plain"]
    return block["entries"][block["owners"][method]]


def generate(v, s, c):
    draft = v["drafts"]["free"]
    d = draft["drawing"]
    cache = {}
    owners = {}
    entries = {}
    for m in ARMS:
        prior = previous(m, s, c)
        rules = prior["rules"]
        key = compact(rules)
        if key in cache:
            owners[m] = cache[key]
            continue
        owners[m] = m
        cache[key] = m
        if d["status"] != "ok":
            if prior["drawing"]["status"] == "ok" or rules:
                raise ValueError("Rejection drift")
            entries[m] = {
                "drawing": d,
                "rules": [],
                "solution": {"status": "generation_rejected"},
                "stats": {},
            }
            continue
        geom, stats = decode(draft, rules)
        if geom["stitches"] != prior["drawing"]["geometry"]["stitches"]:
            raise ValueError("Address drift")
        try:
            parse_output(compact(geom), "geometry")
        except ERRORS as e:
            drawing = {
                "status": "generation_rejected",
                "reason": str(e),
                "geometry": geom,
            }
            solution = {"status": "generation_rejected"}
        else:
            drawing = {"status": "ok", "geometry": geom}
            solution = solve(drawing, {"independent": rules})["independent"]
        entries[m] = {
            "drawing": drawing,
            "rules": rules,
            "solution": solution,
            "stats": stats,
        }
    return {"owners": owners, "entries": entries}


def setup(vec, source, control):
    roots = (vec, source, control)
    names = ("draw_panel_vectors", "draw_signed_feed", "draw_geometry_controls")
    meta, files = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        meta[0]["small"]
        or meta[2]["archives"][1:] != hashes[:2]
        or meta[0]["paired"] != meta[2]["paired"]
    ):
        raise ValueError("Wrong vectors")
    return roots, files, hashes


def fetch(roots, files, i):
    name = f"case_{i:03d}.json"
    a = [f[name] for f in files]
    v, s, c = [checked(d, f, i) for d, f in zip(roots, files, strict=True)]
    if s["base"] != a[0] or c["input"][1:] != a[:2]:
        raise ValueError("Mixed drawings")
    return name, a, (v, s, c)


def run(vec, source, control, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private output only")
    roots, files, hashes = setup(vec, source, control)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(Path("docs/simultaneous-closure.md")),
            "inputs": hashes,
            "helpers": signature(
                (
                    "simultaneous_closure",
                    "draw_panel_vectors",
                    "draw_signed_feed",
                    "draw_geometry_controls",
                    "predict_receiver",
                    "free_pair_readout",
                    "free_boundary_lengths",
                    "score_stitch_program",
                )
            ),
            "modules": {
                k: digest(Path("sewable", k + ".py"))
                for k in (
                    "gen/schema",
                    "gen/stitch_program",
                    "core/geometry",
                    "core/pattern",
                )
            },
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "draw_simultaneous")[1]
    saved = {}
    for i in range(1, 9 if first else 501):
        name, hashes, block = fetch(roots, files, i)
        row = json.loads(
            compact(dict(rank=i, source=h, input=hashes, **generate(*block)))
        )
        if old and i <= 8 and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("draw", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("vec", "source", "control", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
