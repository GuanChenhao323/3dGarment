"""Generate plans with independent regional readers and intervene on fixed addresses."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_forest_programs import batch
from draw_port_stream import checked
from local_choices import FROZEN
from plan_conditional_links import private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from seam_fragments import signature
from select_graph_ridge import persist
from train_regional_programs import (
    ARMS,
    DIM,
    SEED,
    SPEC,
    D,
    parameters,
    regional,
    stamp,
    visual,
)
from train_typed_links import Slots, backbone, pool

FIT = "17d112de063bc2874e601b766769233029c65a710abb6fbc0127d2bce5b17347"
FIXED = ("intact", "cells_rotated", "regions_rotated", "both_rotated")


def interventions(x):
    if len(x) % 2 or x.shape[1] != 4 * DIM + D:
        raise ValueError("Unpaired inputs")
    a, b = x.split([4 * DIM, D], dim=1)
    shift = x.roll(len(x) // 2, 0)
    c, d = shift.split([4 * DIM, D], dim=1)
    return dict(
        zip(FIXED, (x, torch.cat([a, d], 1), torch.cat([c, b], 1), shift), strict=True)
    )


def restore(model, fit, k, old=False):
    v = read(fit / "done.json")["fits"][k]
    p = fit / (k + ".pt")
    if (
        digest(p) != v["hash"]
        or len(v["loss"]) != 18
        or not np.isfinite(v["loss"]).all()
        or not old
        and v["initial"] != parameters(model)
    ):
        raise ValueError("Wrong checkpoint")
    model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    return model.eval()


def readout(net, x):
    return torch.cat([net.net(x[:112]), net.net(x[112:])])


def check(dec, bank, v, z, merged):
    if "actions" not in v:
        if "failure" not in v:
            raise ValueError("Unrecorded rejection")
        return
    p = dec.offsets[:-1] + np.asarray(v["picks"])
    w = dec.unpack(p, *dec.costs(merged))
    if (
        w["actions"] != v["actions"]
        or abs(w["fine"] - v["regret"]) > 1e-5
        or v["mismatch"]
    ):
        raise ValueError("Invalid cover")
    replay = attach(dec, w, bank, z)
    if any(v[k] != replay[k] for k in ("slots", "stitches", "mode", "operations")):
        raise ValueError("Mismatched addresses")


def on_plan(dec, v, bank, z):
    out = attach(dec, v, bank, z)
    if any(out[k] != v[k] for k in ("slots", "stitches", "mode", "picks", "actions")):
        raise ValueError("Fixed structure changed")
    return out["operations"]


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "typed_draw", "all", "plan_typed_links")
    old = root / "typed_fit/all"
    fit = root / "regional_fit/all"
    info = stamp(root, features, tower, cells, cfg)
    m = read(fit / "done.json")
    orig = read(old / "done.json")
    if not (
        digest(fit / "done.json") == FIT
        and info == read(fit.parent / "protocol.json")
        and m["source"] == digest(fit.parent / "protocol.json")
        and len(x) == 500
        and m["orders"] == cfg["orders"]
        and m["n"] == 10000
        and base["fit"] == info["original"]
        and base["paired"] == cfg["paired"]
        and digest(root / "typed_draw/all/done.json") == FROZEN[0]
        and all(m[k] == orig[k] for k in ("width", "parent", "bank", "keys", "vocab"))
        and all(m["state"][k] == digest(fit / (k + ".npy")) for k in ("mean", "std"))
    ):
        raise ValueError("Different training or images")
    state = {
        k: np.load(fit / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    y, _ = visual(features, tower, cells, "val", 500, state)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    dec = Decoder(keys, vocab)
    search = Search(keys, vocab)
    parent = torch.tensor(m["parent"])
    bank = m["bank"]
    scores = {}
    original = restore(
        Slots(x.shape[1], [range(j) for j in m["width"]]), old, "typed", True
    )
    z = readout(original, x)
    scores["original"] = (z.numpy(), pool(z, parent, len(bank)).numpy())
    fixed = {}
    for k in ARMS:
        torch.manual_seed(SEED)
        net = restore(regional(m["width"]), fit, k)
        z = readout(net, y)
        scores[k] = (z.numpy(), pool(z, parent, len(bank)).numpy())
        if k == "typed":
            fixed = {
                name: readout(net, t).numpy() for name, t in interventions(y).items()
            }
            if not np.array_equal(fixed["intact"], z.numpy()) or not np.allclose(
                fixed["both_rotated"], np.roll(z.numpy(), 250, 0), atol=5e-5
            ):
                raise ValueError("Inconsistent shifts")
    out = root / "regional_draw"
    out.mkdir(exist_ok=True)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "helpers": {
            **info["helpers"],
            **signature(
                (
                    "train_regional_programs",
                    "plan_typed_links",
                    "local_choices",
                    "propose_bundle_graphs",
                    "decode_boundary_bundles",
                    "draw_forest_programs",
                    "read_bundle_roles",
                )
            ),
        },
        "fit": FIT,
        "paired": cfg["paired"],
        "base": FROZEN[0],
        "logits": {k: persist(out / (k + ".npy"), v[1]) for k, v in scores.items()},
    }

    def one(i):
        p = checked(root / "typed_draw", files, i)["plans"]["typed"]
        idx = i - 1
        plans = {}
        for k, (raw, merged) in scores.items():
            v = (
                p
                if k == "original"
                else attach(dec, dec.decode(merged[idx])["joint"], bank, raw[idx])
            )
            check(search, bank, v, raw[idx], merged[idx])
            plans[k] = v
        return {
            "input": files[f"case_{i:03d}.json"],
            "plans": plans,
            "readers": {k: on_plan(dec, p, bank, z[idx]) for k, z in fixed.items()},
        }

    batch(out, meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "tower", "cells"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
