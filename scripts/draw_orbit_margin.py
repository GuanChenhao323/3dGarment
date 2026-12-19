"""Render sealed Joint plans with margin heads and verify Graph and Free."""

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
from train_curve_assignment import restore
from train_orbit_margin import ARMS, reload_heads
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact


@torch.no_grad()
def run(features, data, serial, plain, relations, receiver, base, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(receiver, cfg, plain, relations, False)
    cls = heads(relations, plain, cfg)
    original, small = load(base, cfg, plain, relations, receiver)
    fit = root / "curve_assignment_v2/full"
    prior, pilot = restore(cfg, base, fit)
    models = reload_heads(root, "full", cfg, base)
    graph, gf = inputs(root / "curve_draw", "all", "draw_curve_assignment")
    if graph["fit"] != digest(fit / "done.json") or graph["paired"] != cfg["paired"]:
        raise ValueError("Wrong Graph weights")
    p, pf = inputs(root / "plans", "all", "plan_conditional_links")
    b, bf = inputs(root / "draw", "all", "draw_conditional_links")
    if not (
        not (short or small or pilot)
        and p["paired"] == cfg["paired"]
        and b["weights"][:4]
        == [digest(k / "done.json") for k in (plain, relations, receiver, base)]
        and b["plans"] == digest(root / "plans/all/done.json")
    ):
        raise ValueError("Wrong frozen model")
    out = root / "orbit_draw"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **graph["helpers"],
                **read(fit / "protocol.json")["helpers"],
                **signature(
                    (
                        "train_curve_assignment",
                        "draw_curve_assignment",
                        "train_orbit_margin",
                        "orbit_margin",
                        "draw_conditional_links",
                        "draw_panel_vectors",
                        "draw_prefix_beam",
                        "predict_receiver",
                    )
                ),
            },
            "plan": digest(Path("docs/orbit-training.md")),
            "baseline": digest(root / "draw/all/done.json"),
            "control": digest(root / "curve_draw/all/done.json"),
            "fit": digest(root / "orbit_fit/full/done.json"),
            "paired": p["paired"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "draw_orbit_margin")[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = checked(root / "draw", bf, i)
        if row["input"] != pf[name]:
            raise ValueError("Different plans")
        actions = checked(root / "plans", pf, i)["plans"]["joint"]["actions"]
        block = row["drawings"][row["owners"]["joint"]]
        frozen = block["entries"]["separate"]
        img = x[i - 1 : i]
        draft = render_choice(net, img, cls, recv["independent"], actions, i, 1.1)[
            "drawing"
        ]

        def render(model, img=img, actions=actions, draft=draft, frozen=frozen):
            pred = proposals(net, img, actions, model, cls, draft, frozen["rules"])
            d = pred["late"]["drawing"]
            for stage in ("free", "late"):
                check_frozen(pred[stage]["drawing"], frozen["drawing"])
            return {
                "free": pred["free"],
                "closed": pred["late"],
                "solution": solve_once(d, frozen["rules"]),
            }

        replay = json.loads(compact(render(original)))
        if (
            replay["free"] != block["free"]
            or replay["closed"]["drawing"] != frozen["drawing"]
            or replay["solution"] != frozen["solution"]
        ):
            raise ValueError("Cannot reproduce original drawing or solution")
        archived = checked(root / "curve_draw", gf, i)
        if (
            archived["input"] != [bf[name], pf[name]]
            or archived["rules"] != frozen["rules"]
            or json.loads(compact(render({**original, "free": prior["graph"]})))
            != archived["outputs"]["graph"]
        ):
            raise ValueError("Graph replay failed")
        outputs = {k: render({**original, "free": models[k]}) for k in ARMS}
        result = json.loads(
            compact(
                {
                    "rank": i,
                    "source": h,
                    "input": [bf[name], pf[name], gf[name]],
                    "rules": frozen["rules"],
                    "outputs": outputs,
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != result:
            raise ValueError("Pilot changed")
        record_json(out / name, result)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("render", i, flush=True)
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
