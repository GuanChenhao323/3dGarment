"""Read all roles without inherited gather decisions and project from Free."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import plan
from attach_joint_ease import complete
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_geometry_controls import measured
from draw_interval_program import readouts
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_ease_count import load as ease_fit
from train_interval_program import load
from train_pair_readout import backbone
from train_prevalence_control import load as count_fit

from sewable.gen.stitch_program import compact

READERS = ("categorical", "interval", "measured", "histogram", "ease_count")
ARMS = ("equal", "threshold", "separate", *READERS)
INPUTS = {
    "plans": "plan_conditional_links",
    "draw": "draw_conditional_links",
    "joint_ease": "attach_joint_ease",
}


def policies(pred, frozen, before):
    old = frozen["separate"]
    # Neither the protected gathers nor the lookup enter the new predictions.
    codes = {m: pred[m][0] for m in READERS}
    if complete(old, frozen["lookup"], pred) != frozen:
        raise ValueError("Reader mismatch")
    if len(before) != len(old):
        raise ValueError("Incomplete pre-closure lengths")
    return {
        "equal": [0] * len(old),
        "threshold": [measured(x) for x in before],
        "separate": old,
        **codes,
    }


def project(ctx, i, d, sig):
    p = d["plans"]["plans"]["joint"]
    b = d["draw"]
    entry = b["drawings"][b["owners"]["joint"]]
    raw = entry["free"]
    a = d["joint_ease"]
    if (
        a["input"] != [sig["plans"], sig["draw"]]
        or b["input"] != sig["plans"]
        or a["policies"]["separate"] != entry["entries"]["separate"]["rules"]
    ):
        raise ValueError("Different design")
    if raw["drawing"]["status"] != "ok":
        return {"rejection": raw["drawing"]["status"]}
    tokens = p["actions"]
    if plan(tokens)[1] != raw["drawing"]["geometry"]["stitches"]:
        raise ValueError("Different stitch stream")
    net, x, cls, models = ctx
    pred = readouts(net, x[i - 1 : i], tokens, cls, models)
    rules = policies(pred, a["policies"], raw["before"])
    if tuple(rules) != ARMS:
        raise ValueError("Incomplete predictions")
    solutions = solve(raw["drawing"], rules)
    return {"rules": rules, "solutions": solutions}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    trained,
    histogram,
    ease_count,
    root,
    first,
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    models = load(trained, cfg, plain, relations)
    models["histogram"] = count_fit(histogram, cfg, plain, relations)
    models["ease_count"] = ease_fit(ease_count, cfg, plain, relations)
    ctx = net, x, heads(relations, plain, cfg), models
    src = {k: inputs(root / k, "all", s) for k, s in INPUTS.items()}
    a = src["joint_ease"][0]
    if (
        a["paired"] != cfg["paired"]
        or len(x) != 500
        or a["fit"]
        != [
            digest(z / "done.json")
            for z in (plain, relations, trained, histogram, ease_count)
        ]
        or any(digest(root / k / "all/done.json") != v for k, v in a["sources"].items())
    ):
        raise ValueError("Model provenance")
    out = root / "neutral_joint"
    meta = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/neutral-joint.md")),
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    *INPUTS.values(),
                    "draw_geometry_controls",
                    "predict_receiver",
                    "free_pair_readout",
                    "run_free_boundary",
                    "free_boundary_lengths",
                    "shared_lengths",
                )
            ),
        },
        "paired": a["paired"],
        "fit": a["fit"],
        "sources": {k: digest(root / k / "all/done.json") for k in src},
    }
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        d = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
        result = project(ctx, i, d, sig)
        row = json.loads(compact(dict(result, source=h, rank=i, input=sig)))
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Changed prediction")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("neutral", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "trained",
        "histogram",
        "ease_count",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
