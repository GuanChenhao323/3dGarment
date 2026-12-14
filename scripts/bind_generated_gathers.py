"""Bind emitted gather instructions without reading any development references."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from learn_gather_bindings import load, propose
from predict_stitch_program import digest, record_json
from seam_fragments import signature


def run(paired, trained, draw, out, first):
    dm, df = inputs(draw, "all", "draw_role_amount")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Different source")
    torch.set_num_threads(1)
    net = load(trained, paired)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "learn_gather_bindings",
                    "gather_parameter_groups",
                    "stitch_topology",
                    "draw_port_stream",
                )
            ),
            "trained": digest(trained / "all/done.json"),
            "draw": digest(draw / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "bind_generated_gathers")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            checked(out, pilot, i)
        else:
            e = checked(draw, df, i)["entry"]
            plans = {}
            if e["status"] == "ok":
                obj = e["drafts"][e["owners"]["learned"]]["geometry"]
                plans = propose(net, obj, e["rules"]["learned"])
            record_json(
                out / name,
                {"rank": i, "source": stamp, "input": df[name], "plans": plans},
            )
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "trained", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
