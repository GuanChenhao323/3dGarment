"""Decode matched mask hierarchies with frozen visual inputs and no target labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from decode_quadrant_plans import evidence
from draw_port_stream import checked
from factor_crossings import SOURCE
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_aligned_quotas import Slots
from train_interface_swaps import FIT, local
from train_panel_hierarchy import ARMS, BASE, SPEC, model

METHODS = ("flat", *ARMS)
FIRST = "9f5eddf33ca937411e4fd75aa784e77f8d0131d8d0c0624c3ef7dc087502bc5c"


def verify_fit(root, paired):
    base = root / "hierarchy_fit"
    a = read(base / "protocol.json")
    spec = read(base / "all/done.json")
    if not (
        a["code"] == digest(Path(__file__).with_name("train_panel_hierarchy.py"))
        and a["helpers"] == signature(a["helpers"])
        and a["paired"] == paired
        and a["spec"] == digest(SPEC)
        and a["fit"] == FIT
        and a["donors"] == BASE
        and digest(base / "first/done.json") == FIRST
        and spec["source"] == digest(base / "protocol.json")
        and spec["n"] == 10000
        and all(len(spec["fits"][k]["history"]) == 18 for k in ARMS)
    ):
        raise ValueError("Stale training")
    return a, spec


@torch.no_grad()
def run(features, tower, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = root / "swap_plans"
    prior, idx = inputs(src, "all", "decode_interface_swaps")
    x, m, p = local(root, features, tower, "val")
    meta, fit = verify_fit(root, p["paired"])
    old = root / "swap_fit/all"
    base = root / "hierarchy_fit/all"
    if not (
        digest(src / "all/done.json") == SOURCE
        and prior["paired"] == p["paired"]
        and prior["fit"] == BASE["all"] == digest(old / "done.json")
        and len(x) == 500
    ):
        raise ValueError("Changed Flat")
    keys = list(map(tuple, m["keys"]))
    vocab = m["vocab"]
    dec = Decoder(keys, vocab)
    logits = {}
    for k in METHODS:
        if k == "flat":
            net = Slots(x.shape[1], vocab)
            file = old / "vertical.pt"
            info = read(old / "done.json")["fits"]["vertical"]
        else:
            net = model(x.shape[1], keys, vocab, k)
            file = base / f"{k}.pt"
            info = fit["fits"][k]
        if (
            digest(file) != info["weights"]
            or sum(u.numel() for u in net.parameters()) != info["parameters"]
        ):
            raise ValueError("Changed parameter tensors")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat((net.net(x[:112]), net.net(x[112:]))).numpy()
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite output")
        if k != "flat":
            for j in np.flatnonzero(dec.panels):
                a, b = dec.offsets[j : j + 2]
                if np.max(np.abs(np.exp(z[:, a:b].astype(float)).sum(1) - 1)) > 1e-5:
                    raise ValueError("Unnormalized tree")
        logits[k] = z
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **prior["helpers"],
            **meta["helpers"],
            **signature(
                (
                    "train_panel_hierarchy",
                    "decode_interface_swaps",
                    "decode_quadrant_plans",
                    "decode_boundary_bundles",
                    "factor_crossings",
                    "marginal_draw",
                )
            ),
        },
        "prior": SOURCE,
        "paired": p["paired"],
        "spec": digest(SPEC),
        "fit": digest(base / "done.json"),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        prev = checked(src, idx, i)
        row = {"rank": i, "input": idx[f"case_{i:03d}.json"], "plans": {}, "logits": {}}
        for k in METHODS:
            z = logits[k][i - 1]
            if k == "flat":
                plan = prev["plans"]["vertical"]
                if z.tolist() != prev["logits"]["vertical"]:
                    raise ValueError("Changed Flat logits")
            else:
                plan = dec.decode(z)["joint"]
            evidence(dec, z, plan)
            row["plans"][k] = plan
            row["logits"][k] = z.tolist()
        rows.append(row)
        if i % 100 == 0:
            print("decoded", i, flush=True)
    seal(root / "hierarchy_plans", stamp, rows, first)
    print(
        "compiled", {k: sum("actions" in r["plans"][k] for r in rows) for k in METHODS}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "tower", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
