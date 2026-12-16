"""Render the two guarded heads without reading validation targets or scores."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen, solve_once
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_bounded_centers import restore_bounded
from train_curve_assignment import restore
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact


def draw(net, img, actions, base, cls, receiver, models):
    draft = render_choice(net, img, cls, receiver, actions, base["rank"], 1.1)[
        "drawing"
    ]
    block = base["drawings"][base["owners"]["joint"]]
    frozen = block["entries"]["separate"]
    pred = proposals(net, img, actions, models, cls, draft, frozen["rules"])
    for k in ("free", "late"):
        check_frozen(pred[k]["drawing"], frozen["drawing"])
    ev = solve_once(pred["late"]["drawing"], frozen["rules"])
    return json.loads(
        compact({"free": pred["free"], "closed": pred["late"], "solution": ev})
    )


@torch.no_grad()
def run(features, data, serial, plain, relations, receiver, base, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(receiver, cfg, plain, relations, False)
    cls = heads(relations, plain, cfg)
    frozen, small = load(base, cfg, plain, relations, receiver)
    old = root / "curve_assignment_v2/full"
    previous, pilot = restore(cfg, base, old)
    fit = root / "bounded_centers/full"
    models = restore_bounded(root, cfg, base, "full")
    p, pf = inputs(root / "plans", "all", "plan_conditional_links")
    b, bf = inputs(root / "draw", "all", "draw_conditional_links")
    c, cf = inputs(root / "curve_draw", "all", "draw_curve_assignment")
    if not (
        not (short or small or pilot)
        and p["paired"] == c["paired"] == cfg["paired"]
        and b["weights"][:4]
        == [digest(k / "done.json") for k in (plain, relations, receiver, base)]
        and b["plans"] == digest(root / "plans/all/done.json")
        and c["baseline"] == digest(root / "draw/all/done.json")
        and c["fit"] == digest(old / "done.json")
    ):
        raise ValueError("Unmatched inputs")
    out = root / "bounded_draw"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(Path("docs/bounded-centers.md")),
            "helpers": {
                **c["helpers"],
                **read(fit / "protocol.json")["helpers"],
                **signature(("train_bounded_centers", "draw_curve_assignment")),
            },
            "paired": c["paired"],
            "fit": digest(fit / "done.json"),
            "original": digest(root / "curve_draw/all/done.json"),
        },
    )
    h = digest(out / "protocol.json")
    prev = None if first else inputs(out, "first", "draw_bounded_centers")[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        actions = checked(root / "plans", pf, i)["plans"]["joint"]["actions"]
        original = checked(root / "draw", bf, i)
        unbounded = checked(root / "curve_draw", cf, i)
        rules = original["drawings"][original["owners"]["joint"]]["entries"][
            "separate"
        ]["rules"]
        if (
            original["input"] != pf[name]
            or unbounded["rules"] != rules
            or unbounded["input"] != [bf[name], pf[name]]
        ):
            raise ValueError("Changed drawing")
        args = (net, x[i - 1 : i], actions, original, cls, recv["independent"])
        if i in PILOT:
            for k, head in previous.items():
                if draw(*args, {**frozen, "free": head}) != unbounded["outputs"][k]:
                    raise ValueError("Cannot reproduce unguarded heads")
        outputs = {k: draw(*args, {**frozen, "free": v}) for k, v in models.items()}
        row = {
            "source": h,
            "rank": i,
            "input": unbounded["input"],
            "original": cf[name],
            "rules": rules,
            "outputs": outputs,
        }
        if prev and i in PILOT and checked(out, prev, i) != row:
            raise ValueError("Different bounded pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("drawn", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "base",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
