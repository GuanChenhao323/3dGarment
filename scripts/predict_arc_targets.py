"""Read calibrated directed amounts without reference or metric arc inputs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_gather_vectors import load as bank
from grade_gather_vectors import PRED
from ordered_drawings import relative
from paired_program_peers import DEVELOPMENT, archive
from predict_gather_vectors import BANK, CROSS, index
from predict_stitch_program import digest
from project_stitch_addresses import answers
from seam_fragments import signature
from stitch_topology import structure
from train_arc_targets import ARMS, PLAN, Head, descriptors, load, setup
from visual_gather_votes import FEATURES, features

FIT = "18b612ac69893774eb920868bb74b40540fe6d39e53e94398e4a4105fe6b04b8"
READERS = (*ARMS, "shift")


def models(root):
    directory, stamp = load(root)
    if digest(directory / "done.json") != FIT:
        raise ValueError("Wrong arc models")
    grid = torch.tensor(stamp["grid"], dtype=torch.float64)
    nets = {}
    for arm in ARMS:
        net = Head(len(grid))
        net.load_state_dict(
            torch.load(directory / (arm + ".pt"), map_location="cpu", weights_only=True)
        )
        nets[arm] = net.eval()
    return grid, nets


def lengths(scale, t):
    s = 100 * math.exp(scale)
    if not math.isfinite(s + t) or s <= 0 or t < 1.1:
        raise ValueError("Invalid prediction")
    return [s * math.sqrt(t), s / math.sqrt(t)]


@torch.no_grad()
def predict(g, ops, im, grid, net, regression=False):
    roles = [0 if op == 0 else (op[0], op[1], 0) for op in relative(structure(g), ops)]
    row = descriptors(g, roles)
    if not row:
        return {}
    z = torch.from_numpy(np.stack(list(row.values())))
    sizes, logits = net(z, im.reshape(1, -1).expand(len(row), -1))
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logit")
    vals = (
        (logits.double().softmax(1) @ grid.log()).exp().clamp(1.1, 3.0)
        if regression
        else grid[logits.argmax(1)]
    )
    return {
        k: [t, *lengths(s, t)]
        for k, t, s in zip(row, vals.tolist(), sizes.tolist(), strict=True)
    }


def run(feat, data, val, root, first):
    setup()
    grid, nets = models(root)
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(root / "vector_fit/all/done.json") != BANK:
        raise ValueError("Unexpected cohort")
    index(bank(data, root), cases)
    src = root / "cycle_amounts"
    prev = root / "vector_predictions"
    if digest(src / "all/done.json") != CROSS or digest(prev / "all/done.json") != PRED:
        raise ValueError("Modified predictions")
    _, ci = inputs(src, "all", "predict_cycle_amounts")
    _, pi = inputs(prev, "all", "predict_gather_vectors")
    q = torch.from_numpy(features(feat)[1]).float()
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "training": FIT,
        "source": [FEATURES, seal, CROSS, PRED],
        "helpers": signature(
            (
                "train_arc_targets",
                "fit_gather_vectors",
                "train_cycle_shape",
                "ordered_drawings",
                "stitch_topology",
                "project_stitch_addresses",
                "visual_gather_votes",
                "predict_gather_vectors",
                "paired_program_peers",
                "draw_port_stream",
            )
        ),
    }

    def one(i, name):
        c = checked(src, ci, i)["geometry"]
        prevrow = checked(prev, pi, i)
        if (
            prevrow["input"] != ci[name]
            or prevrow["design"] != cases[i - 1]["design_id"]
            or (c is None) != (prevrow["plan"] is None)
        ):
            raise ValueError("Rank drift")
        predictions = None
        if c is not None:
            g = json.loads(texts["geometry"][i - 1])
            ops = c["shape"]["contour"]
            requests = prevrow["plan"]["groups"]
            predictions = {}
            for arm in READERS:
                im = q[(i - 1 + 250) % 500] if arm == "shift" else q[i - 1]
                if arm == "dark":
                    im = torch.zeros_like(im)
                out = predict(
                    g,
                    ops,
                    im,
                    grid,
                    nets["interval" if arm == "shift" else arm],
                    arm == "regression",
                )
                if set(out) != {tuple(r["key"]) for r in requests} or len(out) != len(
                    requests
                ):
                    raise ValueError("Wrong addresses")
                predictions[arm] = [out[tuple(r["key"])] for r in requests]
        return {
            "input": [ci[name], pi[name]],
            "design": prevrow["design"],
            "pred": predictions,
        }

    path = root / "arc_target_predictions"
    rows = archive(path, stamp, first, one)
    print(
        sum(len(r["pred"]["interval"]) for r in rows if r["pred"]),
        digest(path / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "data", "val", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
