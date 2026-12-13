"""Exchange final rules across two frozen image-generated closures. No references."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact

NAMES = ("draw_geometry_controls", "draw_signed_feed")
POLICIES = ("equal", "separate")


def drawings(d, s):
    src = s["paths"]["plain"]
    a = d["entries"][d["owners"]["equal"]]
    b = src["entries"][src["owners"]["separate"]]
    if any(a["rules"]) or a["drawing"]["status"] != b["drawing"]["status"]:
        raise ValueError("Wrong comparison")
    if a["drawing"]["status"] == "ok":
        edges = [e["drawing"]["geometry"]["stitches"] for e in (a, b)]
        if edges[0] != edges[1] or any(
            len(e["rules"]) != len(edges[0]) for e in (a, b)
        ):
            raise ValueError("Different stitch identities")
    return {"equal": a, "separate": b}


def cross(src, replay):
    result = {}
    for start, arm in src.items():
        other = next(k for k in POLICIES if k != start)

        def project(k, arm=arm):
            return solve(arm["drawing"], {"independent": src[k]["rules"]})[
                "independent"
            ]

        if replay and json.loads(compact(project(start))) != arm["solution"]:
            raise ValueError("Projection replay drift")
        result[start] = (
            arm["solution"] if arm["rules"] == src[other]["rules"] else project(other)
        )
    return result


def run(controls, signed, out, first):
    roots = (controls, signed)
    mm, h = zip(
        *(inputs(p, "all", n) for p, n in zip(roots, NAMES, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or mm[0]["archives"][2] != hashes[1]
    ):
        raise ValueError("Different generation")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **mm[0]["helpers"],
                **signature(
                    (
                        *NAMES,
                        "predict_receiver",
                        "free_pair_readout",
                        "run_free_boundary",
                        "free_boundary_lengths",
                    )
                ),
            },
            "inputs": hashes,
            "paired": mm[0]["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "cross_closure_rules")[1]
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        d, s = [checked(r, z, i) for r, z in zip(roots, h, strict=True)]
        hh = [z[f] for z in h]
        if d["input"] != [s["input"], s["base"], hh[1]]:
            raise ValueError("Wrong drawing")
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            "cross": cross(drawings(d, s), i <= 8),
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if not first and i <= 8 and pilot[f] != files[f]:
            raise ValueError("Pilot changed")
        if i <= 8 or i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("controls", "signed", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
