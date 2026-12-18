"""Seal single-image exact cover plans before any target or training support comparisons."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from decode_quadrant_plans import evidence
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_interface_swaps import ARMS, FIT, PLAN, Slots, local

ORIGINAL = "d23317d0145f4c2c7baa065bbf7e1b8cc85b7dbc9f4e57b94513d84b565e550a"


@torch.no_grad()
def run(features, tower, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = root / "swap_fit"
    m = read(folder / "protocol.json")
    fit = read(folder / "all/done.json")
    orig = root / "quadrant_plans"
    prev, idx = inputs(orig, "all", "decode_quadrant_plans")
    x, old, p = local(root, features, tower, "val")
    if not (
        digest(orig / "all/done.json") == ORIGINAL
        and p["paired"] == prev["paired"] == m["paired"]
        and prev["fit"] == m["fit"] == FIT
        and fit["source"] == digest(folder / "protocol.json")
        and fit["n"] == 10000
        and m["code"] == digest(Path(__file__).with_name("train_interface_swaps.py"))
        and m["helpers"] == signature(m["helpers"])
        and m["plan"] == digest(PLAN)
    ):
        raise ValueError("Changed fit")
    vocab = old["vocab"]
    dec = Decoder(list(map(tuple, old["keys"])), vocab)
    logits = {}
    for k in ARMS:
        path = folder / "all" / f"{k}.pt"
        model = Slots(1440, vocab)
        if digest(path) != fit["fits"][k]["weights"]:
            raise ValueError("Changed model")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        logits[k] = torch.cat((model.net(x[:112]), model.net(x[112:]))).numpy()
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **prev["helpers"],
            **m["helpers"],
            **signature(
                ("train_interface_swaps", "decode_quadrant_plans", "marginal_draw")
            ),
        },
        "fit": digest(folder / "all/done.json"),
        "paired": m["paired"],
        "plan": m["plan"],
        "original": ORIGINAL,
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        checked(orig, idx, i)
        r = {"rank": i, "input": idx[f"case_{i:03d}.json"], "plans": {}, "logits": {}}
        for k in ARMS:
            z = logits[k][i - 1]
            plan = dec.decode(z)["joint"]
            evidence(dec, z, plan)
            r["plans"][k] = plan
            r["logits"][k] = z.tolist()
        rows.append(r)
        if i % 100 == 0:
            print("decoded", i, flush=True)
    seal(root / "swap_plans", stamp, rows, first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "tower", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
