"""Project multiple blind rule predictions from one identical closed drawing."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_geometry_controls import measured
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from run_free_boundary import attempt
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

ARMS = ("post", "margin", "separate", "coupled", "measured", "threshold")


def generate(v, s):
    z = v["drafts"]["free"]
    d = z["drawing"]
    if d["status"] != "ok":
        return {
            "owners": dict.fromkeys(ARMS, "post"),
            "entries": {
                "post": {"solution": {"status": "generation_rejected"}, "ops": []}
            },
        }
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    keys = sorted(pair(t.a, t.b) for t in p.stitches)
    eq = [["seam_equal", *key] for key in keys]
    block = s["paths"]["plain"]
    rules = {
        m: block["entries"][block["owners"][m]]["rules"]
        for m in ("separate", "coupled", "measured")
    }
    rules.update(
        post=[0] * len(eq),
        margin=rules["separate"],
        threshold=[measured(x) for x in z["before"]],
    )
    cache = {}
    entries = {}
    owners = {}
    for m in ARMS:
        codes = rules[m]
        ops = (
            sorted(expand(obj, codes), key=lambda op: pair(*op[1:3]))
            if any(codes)
            else eq
        )
        if len(codes) != len(eq) or [pair(*op[1:3]) for op in ops] != keys:
            raise ValueError("Wrong addresses")
        tight = m != "margin" and any(codes)
        key = (compact(ops), tight)
        if key not in cache:
            solution = (
                v["solutions"]["free"]["equal"]
                if m == "post"
                else attempt(p, ops, True, tight)
            )
            cache[key] = m
            entries[m] = {"ops": ops, "solution": solution}
        owners[m] = cache[key]
    return {"entries": entries, "owners": owners}


def run(vec, source, out, first):
    names = ("draw_panel_vectors", "draw_signed_feed")
    vm, vh = inputs(vec, "all", names[0])
    sm, sh = inputs(source, "all", names[1])
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or vm["small"]
        or sm["base"] != digest(vec / "all/done.json")
    ):
        raise ValueError("Changed predictions")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **vm["helpers"],
                **sm["helpers"],
                **signature(
                    (
                        *names,
                        "draw_geometry_controls",
                        "free_boundary_lengths",
                        "run_free_boundary",
                        "shared_lengths",
                    )
                ),
            },
            "paired": vm["paired"],
            "inputs": [digest(p / "all/done.json") for p in (vec, source)],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        v = checked(vec, vh, i)
        s = checked(source, sh, i)
        if s["base"] != vh[f]:
            raise ValueError("Wrong drawing")
        record_json(
            out / f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": [vh[f], sh[f]],
                        **generate(v, s),
                    }
                )
            ),
        )
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("vec", "source", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
