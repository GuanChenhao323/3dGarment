"""Make and seal optional-panel plans from image logits without reading targets."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from conditional_links import Conditional
from decode_boundary_bundles import Decoder
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from propose_bundle_graphs import BLIND, FIT, Search
from seam_fragments import signature
from train_pair_readout import backbone

PILOT = (*range(1, 9), *range(113, 121))
ARMS = ("joint", "half", "conditional")


def private(root):
    if not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private storage only")


@torch.no_grad()
def run(features, data, serial, plain, archive, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = archive / "fit"
    blind = archive / "blind"
    m, f = inputs(blind, "all", "decode_boundary_bundles")
    if (
        digest(fit / "all/done.json") != FIT
        or digest(blind / "all/done.json") != BLIND
        or m["fit"] != FIT
    ):
        raise ValueError("Wrong bundle fit")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    if m["paired"] != cfg["paired"] or len(x) != 500:
        raise ValueError("Changed inputs")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    decoder = Decoder(keys, vocab)
    search = Search(keys, vocab)
    adjust = Conditional(keys, vocab)
    logits = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    out = root / "plans"
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **signature(
                    (
                        "decode_boundary_bundles",
                        "conditional_links",
                        "propose_bundle_graphs",
                        "draw_port_stream",
                        "compare_vertex_transfer",
                        "direct_gather_mode",
                    )
                ),
            },
            "plan": digest(Path("docs/conditional-links.md")),
            "fit": FIT,
            "blind": BLIND,
            "paired": m["paired"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "plan_conditional_links")[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        z = logits[i - 1]
        name = f"case_{i:03d}.json"
        predictions = {}
        for k, scores in adjust.scores(z).items():
            if k == "joint" and i > 112:
                prev = checked(blind, f, i)["plans"]["joint"]
                fine, broad = search.costs(z)
                trial = search.unpack(
                    np.array(prev["picks"]) + search.offsets[:-1], fine, broad
                )
                if (
                    prev["actions"] != trial["actions"]
                    or abs(trial["fine"] - prev["regret"]) > 1e-5
                ):
                    raise ValueError("Failed to replay old Joint solution")
                v = prev
            else:
                v = decoder.decode(scores)["joint"]
            predictions[k] = v
        row = {"rank": i, "source": h, "input": f.get(name), "plans": predictions}
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("plan", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "archive", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
