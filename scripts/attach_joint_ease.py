"""Complete only predicted equalities on Joint plans. No access to held-out labels."""

import argparse
import hashlib
from pathlib import Path

import torch
from action_lookup import addresses
from add_ease_instructions import attach, infer, train
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_interval_program import readouts
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_ease_count import load as ease_fit
from train_interval_program import load
from train_pair_readout import backbone
from train_prevalence_control import load as count_fit

from sewable.gen.stitch_program import expand

ARMS = (
    "separate",
    "lookup",
    "fixed",
    "categorical",
    "interval",
    "measured",
    "histogram",
    "ease_count",
)


def complete(base, lookup, pred):
    result = {
        "separate": base,
        "lookup": attach(base, lookup),
        "fixed": attach(base, [["ease", t[1], 0.05] if t else 0 for t in lookup]),
    }
    for k, (rules, _) in pred.items():
        result[k] = attach(base, [r if r and r[0] == "ease" else 0 for r in rules])
    if set(result) != set(ARMS):
        raise ValueError("Missing source")
    for row in result.values():
        if any(
            a != b and (a or not b or b[0] != "ease")
            for a, b in zip(base, row, strict=True)
        ):
            raise ValueError("Unexpected gather change")
    return result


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
    cls = heads(relations, plain, cfg)
    models = load(trained, cfg, plain, relations)
    models["histogram"] = count_fit(histogram, cfg, plain, relations)
    models["ease_count"] = ease_fit(ease_count, cfg, plain, relations)
    p, pf = inputs(root / "plans", "all", "plan_conditional_links")
    d, df = inputs(root / "draw", "all", "draw_conditional_links")
    if not (
        p["paired"] == cfg["paired"]
        and d["weights"][:2] == [digest(z / "done.json") for z in (plain, relations)]
        and d["plans"] == digest(root / "plans/all/done.json")
        and len(x) == 500
    ):
        raise ValueError("Split mismatch")
    table = train(data, cfg["paired"])
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **d["helpers"],
            **signature(
                (
                    "action_lookup",
                    "add_ease_instructions",
                    "draw_interval_program",
                    "train_ease_count",
                    "train_prevalence_control",
                    "train_interval_program",
                    "plan_conditional_links",
                    "draw_conditional_links",
                )
            ),
        },
        "plan": digest(Path("docs/joint-ease.md")),
        "paired": p["paired"],
        "fit": [
            digest(z / "done.json")
            for z in (plain, relations, trained, histogram, ease_count)
        ],
        "sources": {k: digest(root / k / "all/done.json") for k in ("plans", "draw")},
    }
    out = root / "joint_ease"
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        a = checked(root / "plans", pf, i)["plans"]["joint"]["actions"]
        b = checked(root / "draw", df, i)
        if b["input"] != pf[name]:
            raise ValueError("Wrong drawing")
        item = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
        obj = item["drawing"]["geometry"]
        key, seams, _ = addresses(a)
        if seams != obj["stitches"]:
            raise ValueError("Different stitch order")
        _, extra = infer(
            table, a, {"stream": hashlib.sha256(key).hexdigest(), "n": len(seams)}
        )
        pred = readouts(net, x[i - 1 : i], a, cls, models)
        policies = complete(item["rules"], extra, pred)
        for rules in policies.values():
            expand(obj, rules)
        rows[i] = {"rank": i, "input": [pf[name], df[name]], "policies": policies}
        if i % 100 == 0:
            print("predicted", i, flush=True)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    saved = {}
    for i, row in rows.items():
        name = f"case_{i:03d}.json"
        row["source"] = h
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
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
