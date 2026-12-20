"""Read pre-clamp gather scores at the same predicted seam and physical donor."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT
from paired_program_peers import archive
from predict_cycle_amounts import SHAPE
from predict_cycle_shape import MODELS
from predict_given_cycles import FIT
from predict_stitch_program import digest
from project_stitch_addresses import answers
from replay_cycle_precision import batch64
from seam_fragments import signature
from train_cycle_messages import decode, setup
from train_cycle_messages import load as base
from train_cycle_shape import channels, load, network, view
from visual_gather_votes import PAIRING, features

PLAN = Path("docs/gather-context-scores.md")
CONTEXT = (*MODELS, "dark", "shift")


def extract(obj, pred, nets, q, j):
    row = channels(obj)
    values = {}
    for k in CONTEXT:
        model = k if k != "shift" else "shape"
        arm = "graph" if model == "dark" else model
        i = (j + 250) % 500 if k == "shift" else j
        logits, z = nets[model](
            q[i : i + 1],
            batch64([view(row, arm)]),
            "dark" if model == "dark" else "graph",
        )
        replay = decode(logits, z)
        if k in MODELS and replay != pred[k]:
            raise ValueError("Changed archived network output")
        values[k] = z.tolist()
    scores = []
    for h, (stitch, op) in enumerate(zip(obj["stitches"], pred["shape"], strict=True)):
        if op and op[0] == "gather":
            scores.append(
                {
                    "donor": stitch[op[1]],
                    "raw": {k: values[k][h][2 + op[1]] for k in CONTEXT},
                }
            )
    return scores


@torch.no_grad()
def run(feat, paired, val, root, first):
    setup()
    base(paired, root)
    load(paired, root)
    src = root / "shape_predictions"
    cases, texts, seal = answers(val.parent / "paired", val, False)
    meta, idx = inputs(src, "all", "predict_cycle_shape")
    if (
        seal != DEVELOPMENT
        or digest(src / "all/done.json") != SHAPE
        or digest(root / "cycle_fit/all/done.json") != FIT
        or digest(root / "shape_fit/all/done.json") != meta["shape"]
    ):
        raise ValueError("Different inputs")
    q = torch.from_numpy(features(feat)[1]).float().double()
    nets = {}
    for k in (*MODELS, "dark"):
        model = network("graph" if k == "dark" else k)
        folder = root / ("cycle_fit" if k in ("graph", "dark") else "shape_fit") / "all"
        model.load_state_dict(
            torch.load(folder / (k + ".pt"), map_location="cpu", weights_only=True)
        )
        nets[k] = model.double().eval()
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "base": FIT,
        "shape": SHAPE,
        "paired": PAIRING,
        "val": seal,
        "helpers": {
            **meta["helpers"],
            **signature(
                ("predict_cycle_shape", "predict_cycle_amounts", "draw_port_stream")
            ),
        },
    }

    def one(i, name):
        p = checked(src, idx, i)
        if p["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Order drift")
        pred = p["pred"]["geometry"]
        return {
            "input": idx[name],
            "scores": None
            if pred is None
            else extract(json.loads(texts["geometry"][i - 1]), pred, nets, q, i - 1),
        }

    out = root / "gather_context"
    rows = archive(out, stamp, first, one)
    print(
        sum(r["scores"] is not None for r in rows),
        sum(len(r["scores"] or []) for r in rows),
    )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "paired", "val", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
