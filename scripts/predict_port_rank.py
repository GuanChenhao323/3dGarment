"""Rank the sealed sum-loss menus without consulting any development labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_port_components import ARMS
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_pair_readout import backbone
from train_port_rank import READERS, SPEC, Slots, stamp

FROZEN = "3ae76264cd02ace1afc5874fe612a15f9345122738b2262b731deda0419bf20a"
METHODS = (*READERS, "shift")


def select(r, starts, codes, scores):
    ids = r["menus"]["sum"]
    if ids[0] != 0 or len(ids) > 4 or len(set(ids)) != len(ids):
        raise ValueError("Wrong plan set")
    options = np.stack([codes[starts + np.array(r["plans"][j]["picks"])] for j in ids])
    if len(np.unique(options, axis=0)) != len(ids):
        raise ValueError("Duplicate named graph")
    result = {}
    for method, z in scores.items():
        delta = (z[options].astype(float) - z[options[0]].astype(float)).sum(1)
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite ranking")
        result[method] = {
            "choice": ids[int(delta.argmax())],
            "relative": delta.tolist(),
        }
    return result


@torch.no_grad()
def run(features, data, serial, plain, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    folder = root / "port_rank_fit"
    model = folder / "all/done.json"
    m = read(model)
    plans = root / "port_components"
    prior, idx = inputs(plans, "all", "draw_port_components")
    if (
        stamp(root, data, plain, cfg) != read(folder / "protocol.json")
        or m["source"] != digest(folder / "protocol.json")
        or m["n"] != 10000
        or len(x) != 500
        or m["orders"] != cfg["orders"]
        or prior["paired"] != cfg["paired"]
        or digest(plans / "all/done.json") != FROZEN
    ):
        raise ValueError("Changed training or plans")
    starts = np.cumsum(
        [0] + list(map(len, read(root / "typed_fit/all/done.json")["vocab"]))
    )[:-1]
    codes = np.array(m["codes"])
    scores = {}
    for k in READERS:
        net = Slots(x.size(1), [range(w) for w in m["widths"]])
        weights = model.with_name(k + ".pt")
        if digest(weights) != m["fits"][k]["weights"]:
            raise ValueError("Missing weights")
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        net.eval()
        scores[k] = net.net(x).numpy()
    scores["shift"] = np.roll(scores["component"], 250, axis=0)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": digest(model),
        "origin": FROZEN,
        "paired": prior["paired"],
        "helpers": signature(
            (
                "train_port_rank",
                "train_aligned_quotas",
                "draw_port_components",
                "train_pair_readout",
                "draw_forest_programs",
                "direct_gather_mode",
            )
        ),
    }

    def one(i):
        draw = checked(plans, idx, i)
        values = {k: z[i - 1] for k, z in scores.items()}
        return {
            "input": idx[f"case_{i:03d}.json"],
            "runs": {k: select(draw["runs"][k], starts, codes, values) for k in ARMS},
        }

    batch(root / "port_rank_draw", meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
