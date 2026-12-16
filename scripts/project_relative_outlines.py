"""Project rules at generated stitch addresses with no access to grading records."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_relative_outlines import MODES

from sewable.gen.stitch_program import compact

ARMS = ("free", *MODES)


def originals(base):
    block = base["drawings"][base["owners"]["joint"]]
    return block["entries"]["separate"], block["free"]


def drawings(base, new):
    initial, free = originals(base)
    yield "free", initial["drawing"], free
    for k in MODES:
        x = new["outputs"][k]
        d = x["closed"]["drawing"]
        if (
            d["status"] == "ok"
            and d["geometry"]["stitches"] != initial["drawing"]["geometry"]["stitches"]
        ):
            raise ValueError("Changed seam addresses")
        yield k, d, x["free"]


def run(root, first):
    private(root)
    b, bf = inputs(root / "draw", "all", "draw_conditional_links")
    m, mf = inputs(root / "draw_outlines", "all", "draw_relative_outlines")
    if m["baseline"] != digest(root / "draw/all/done.json") or m["plan"] != digest(
        Path("docs/relative-outlines.md")
    ):
        raise ValueError("Changed plans")
    out = root / "project_outlines"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **b["helpers"],
                **m["helpers"],
                **signature(
                    (
                        "draw_relative_outlines",
                        "predict_receiver",
                        "train_relative_outlines",
                    )
                ),
            },
            "baseline": m["baseline"],
            "draw": digest(root / "draw_outlines/all/done.json"),
            "paired": m["paired"],
            "plan": digest(Path("docs/outline-projection.md")),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "project_relative_outlines")[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        base = checked(root / "draw", bf, i)
        new = checked(root / "draw_outlines", mf, i)
        if new["input"] != bf[name]:
            raise ValueError("Image order changed")
        frozen, _ = originals(base)
        rules = frozen["rules"]
        solutions = {
            k: solve(d, {"independent": rules})["independent"]
            for k, d, _ in drawings(base, new)
        }
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": h,
                    "input": [bf[name], mf[name]],
                    "rules": rules,
                    "solutions": solutions,
                }
            )
        )
        if row["solutions"]["free"] != frozen["solution"]:
            raise ValueError("Original projection differs")
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("projected", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
