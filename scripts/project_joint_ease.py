"""Execute alternative allowances from one unmodified drawing per image."""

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

from sewable.gen.stitch_program import compact

POLICIES = ("separate", "interval", "ease_count", "lookup", "categorical")


def project(item, codes, pilot):
    if codes["separate"] != item["rules"]:
        raise ValueError("Changed baseline")
    if (
        pilot
        and json.loads(
            compact(
                solve(item["drawing"], {"independent": item["rules"]})["independent"]
            )
        )
        != item["solution"]
    ):
        raise ValueError("Pilot projection mismatch")
    cache = {compact(item["rules"]): item["solution"]}
    result = {}
    for k in POLICIES:
        key = compact(codes[k])
        if key not in cache:
            cache[key] = solve(item["drawing"], {"independent": codes[k]})[
                "independent"
            ]
        result[k] = cache[key]
    return result


def run(root, first):
    private(root)
    m, f = inputs(root / "joint_ease", "all", "attach_joint_ease")
    _, df = inputs(root / "draw", "all", "draw_conditional_links")
    if m["sources"]["draw"] != digest(root / "draw/all/done.json") or m[
        "plan"
    ] != digest(Path("docs/joint-ease.md")):
        raise ValueError("Draft mismatch")
    out = root / "project_ease"
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "attach_joint_ease",
                    "predict_receiver",
                    "free_pair_readout",
                    "run_free_boundary",
                    "free_boundary_lengths",
                    "shared_lengths",
                )
            ),
        },
        "plan": digest(Path("docs/joint-ease-execution.md")),
        "inputs": {
            k: digest(root / k / "all/done.json") for k in ("joint_ease", "draw")
        },
    }
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        r = checked(root / "joint_ease", f, i)
        d = checked(root / "draw", df, i)
        if r["input"] != [d["input"], df[name]]:
            raise ValueError("Wrong image")
        item = d["drawings"][d["owners"]["joint"]]["entries"]["separate"]
        results = project(item, r["policies"], i in PILOT)
        rows.append({"rank": i, "input": [f[name], df[name]], "solutions": results})
        if i % 50 == 0:
            print("project", i, flush=True)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    saved = {}
    h = digest(out / "protocol.json")
    for r in rows:
        row = json.loads(compact(dict(r, source=h)))
        i = row["rank"]
        name = f"case_{i:03d}.json"
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
