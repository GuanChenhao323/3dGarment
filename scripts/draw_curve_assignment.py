"""Render sealed Joint plans with original and curve-assignment vector heads."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_curve_assignment import MODES, restore
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact


def check_frozen(d, base):
    if d["status"] != "ok":
        return
    obj = json.loads(compact(d["geometry"]))
    ref = base["geometry"]

    def without_coordinates(panel):
        return {k: v for k, v in panel.items() if k != "verts"}

    if obj["stitches"] != ref["stitches"] or len(obj["panels"]) != len(ref["panels"]):
        raise ValueError("Changed stitch addresses")
    for a, b in zip(obj["panels"], ref["panels"], strict=True):
        if without_coordinates(a) != without_coordinates(b) or len(a["verts"]) != len(
            b["verts"]
        ):
            raise ValueError("Changed curve controls or placement")


def solve_once(d, rules):
    if d["status"] != "ok":
        return {"status": "generation_rejected"}
    return solve(d, {"independent": rules})["independent"]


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
    models, pilot = restore(cfg, base, fit)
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
    out = root / "curve_draw"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **b["helpers"],
                **read(fit / "protocol.json")["helpers"],
                **signature(
                    (
                        "train_curve_assignment",
                        "draw_conditional_links",
                        "draw_panel_vectors",
                        "draw_prefix_beam",
                        "predict_receiver",
                    )
                ),
            },
            "plan": digest(Path("docs/curve-assignment-training.md")),
            "baseline": digest(root / "draw/all/done.json"),
            "fit": digest(fit / "done.json"),
            "paired": p["paired"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "draw_curve_assignment")[1]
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
        outputs = {k: render({**original, "free": models[k]}) for k in MODES}
        result = json.loads(
            compact(
                {
                    "rank": i,
                    "source": h,
                    "input": [bf[name], pf[name]],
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
