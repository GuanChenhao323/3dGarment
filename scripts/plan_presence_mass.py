"""Aggregate active alternatives before exact-cover decoding, without target data."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from propose_bundle_graphs import FIT, Search
from seam_fragments import signature
from train_pair_readout import backbone

ARMS = ("joint", "both", "panels", "links", "shift")
PLANS = "ba255856330d6335df1b80054a2685f8ede2519a518cbff4db827e2049031ec1"


def bonus(z, offsets):
    values = np.asarray(z, dtype=float)
    if (
        len(z) != offsets[-1]
        or offsets[0] != 0
        or not np.isfinite(values).all()
        or min(np.diff(offsets)) < 2
    ):
        raise ValueError("Invalid active groups")
    active = np.ones(len(z), dtype=bool)
    active[offsets[:-1]] = False
    y = np.where(active, values, -np.inf)
    best = np.maximum.reduceat(y, offsets[:-1])
    out = np.logaddexp.reduceat(y, offsets[:-1]) - best
    if min(out) < -1e-10 or np.any(out > np.log(np.diff(offsets) - 1) + 1e-10):
        raise ValueError("Unbounded bonus")
    return np.where(active, np.repeat(np.maximum(0, out), np.diff(offsets)), 0.0)


def scores(z, shift, decoder):
    u = bonus(z, decoder.offsets)
    v = bonus(shift, decoder.offsets)
    p = decoder.is_panel
    return {
        "joint": z,
        "both": z + u,
        "panels": z + u * p,
        "links": z + u * (~p),
        "shift": z + v,
    }


def active_names(keys, choices):
    return [key[0] for key, j in zip(keys, choices, strict=True) if len(key) == 1 and j]


def predict(i, dec, z, old):
    base = old["plans"]["joint"]
    fine, broad = dec.costs(z[i - 1])
    a = dec.unpack(np.array(base["picks"]) + dec.offsets[:-1], fine, broad)
    if a["actions"] != base["actions"] or abs(a["fine"] - base["regret"]) > 1e-5:
        raise ValueError("Joint objective drift")
    if i in PILOT and dec.decode(z[i - 1])["joint"]["actions"] != base["actions"]:
        raise ValueError("Changed pilot")
    result = {}
    for k, w in scores(z[i - 1], z[i % len(z)], dec).items():
        v = base if k == "joint" else dec.decode(w)["joint"]
        local = [
            int(np.argmax(w[a:b]))
            for a, b in zip(dec.offsets[:-1], dec.offsets[1:], strict=True)
        ]
        if "actions" in v:
            ff, bb = dec.costs(w)
            ids = np.array(v["picks"]) + dec.offsets[:-1]
            before = np.array(base["picks"]) + dec.offsets[:-1]
            if (
                ff[ids].sum() > ff[before].sum() + 1e-5
                or dec.unpack(ids, ff, bb)["actions"] != v["actions"]
            ):
                raise ValueError("Invalid selection")
        result[k] = {
            "plan": v,
            "local": active_names(dec.keys, local),
            "selected": active_names(dec.keys, v["picks"]) if "actions" in v else [],
        }
    return result


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = root.parent / "fit"
    src = root / "plans"
    m, idx = inputs(src, "all", "plan_conditional_links")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    if (
        m["fit"] != FIT
        or digest(fit / "all/done.json") != FIT
        or m["paired"] != cfg["paired"]
        or len(x) != 500
        or digest(src / "all/done.json") != PLANS
    ):
        raise ValueError("Wrong fit")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    dec = Search(keys, vocab)
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy().astype(float)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(Path("docs/presence-mass.md")),
        "plans": PLANS,
        "paired": cfg["paired"],
        "fit": FIT,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "plan_conditional_links",
                    "marginal_draw",
                    "boundary_bundles",
                    "propose_bundle_graphs",
                    "train_pair_readout",
                )
            ),
        },
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        r = predict(i, dec, z, checked(src, idx, i))
        rows.append({"rank": i, "input": idx[f"case_{i:03d}.json"], "pred": r})
        if i % 50 == 0:
            print("planned", i, flush=True)
    seal(root / "presence_mass", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
