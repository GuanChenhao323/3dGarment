"""Seal predictions on supplied coordinates and both independent 8B output streams."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW, archive
from predict_given_cycles import FIT, cohort
from predict_stitch_program import digest
from project_stitch_addresses import ARMS, answers
from replay_cycle_precision import PLAN, batch64
from seam_fragments import signature
from train_cycle_messages import decode, setup
from train_cycle_messages import load as base
from train_cycle_shape import channels, load, network, view
from visual_gather_votes import PAIRING, features

from sewable.gen.train import target_of

MODELS = ("graph", "shape", "metric")


def predict(g, nets, q):
    row = channels(
        {"meta": g["meta"], "panels": g["panels"], "stitches": g["stitches"]}
    )
    return {k: decode(*nets[k](q, batch64([view(row, k)]), "graph")) for k in MODELS}


@torch.no_grad()
def run(feat, paired, val, draw, root, first):
    setup()
    base(paired, root)
    fit = load(paired, root)
    if digest(root / "cycle_fit/all/done.json") != FIT or fit["seams"] != 301662:
        raise ValueError("Wrong training run")
    cases, texts, seal = answers(val.parent / "paired", val, False)
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    if seal != DEVELOPMENT or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Wrong drawings")
    supplied = cohort(paired)
    q = torch.from_numpy(features(feat)[1]).float().double()
    nets = {}
    for k in MODELS:
        model = network(k)
        folder = root / ("cycle_fit" if k == "graph" else "shape_fit") / "all"
        model.load_state_dict(
            torch.load(folder / (k + ".pt"), map_location="cpu", weights_only=True)
        )
        nets[k] = model.double().eval()
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "base": FIT,
        "shape": digest(root / "shape_fit/all/done.json"),
        "pairing": PAIRING,
        "draw": DRAW,
        "val": seal,
        "helpers": signature(
            (
                "train_cycle_messages",
                "train_cycle_shape",
                "replay_cycle_precision",
                "predict_given_cycles",
                "paired_program_peers",
                "project_stitch_addresses",
                "visual_gather_votes",
            )
        ),
    }

    def one(i, name):
        item = checked(draw, idx, i)
        given = supplied[i - 1]
        if (
            item["design"] != given["design_id"]
            or cases[i - 1]["design_id"] != item["design"]
        ):
            raise ValueError("Wrong image")
        image = q[i - 1 : i]
        pred = {"supplied": predict(json.loads(target_of(given)), nets, image)}
        for arm in ARMS:
            pred[arm] = (
                None
                if "invalid" in item["drawings"][arm]
                else predict(json.loads(texts[arm][i - 1]), nets, image)
            )
        return {"input": idx[name], "design": item["design"], "pred": pred}

    folder = root / "shape_predictions"
    rows = archive(folder, stamp, first, one)
    print({k: sum(r["pred"][k] is not None for r in rows) for k in ("supplied", *ARMS)})
    print(digest(folder / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "paired", "val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
