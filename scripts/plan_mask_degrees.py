"""Predict development plans using identically trained and decoded image scores."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT
from seam_fragments import signature
from train_mask_degrees import ARMS, restore
from train_pair_readout import backbone


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    path = root / "plans"
    m, ff = inputs(path, "all", "plan_conditional_links")
    if m["fit"] != FIT or len(x) != 500 or cfg["paired"] != m["paired"]:
        raise ValueError("Source mismatch")
    nets, keys, vocab = restore(root, data, plain, cfg, x, False)
    scores = {
        k: torch.cat([v.net(x[:112]), v.net(x[112:])]).numpy() for k, v in nets.items()
    }
    decoder = Decoder(keys, vocab)
    out = root / "plans_degree"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **read(root / "degrees/protocol.json")["helpers"],
                **signature(("train_mask_degrees", "plan_conditional_links")),
            },
            "paired": cfg["paired"],
            "fit": digest(root / "degrees/all/done.json"),
            "plans": digest(path / "all/done.json"),
            "plan": digest(Path("docs/mask-degrees.md")),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "plan_mask_degrees")[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ref = checked(path, ff, i)["plans"]["joint"]
        if (
            i in PILOT
            and decoder.decode(scores["joint"][i - 1])["joint"]["actions"]
            != ref["actions"]
        ):
            raise ValueError("Joint replay changed")
        plans = {
            k: ref if k == "joint" else decoder.decode(scores[k][i - 1])["joint"]
            for k in ARMS
        }
        row = {"rank": i, "source": h, "input": ff[name], "plans": plans}
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("plan", i, flush=True)
    finish(out, "first" if first else "all", saved)
    print("sealed plans", len(saved), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
