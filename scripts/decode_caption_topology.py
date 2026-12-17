"""Seal caption-conditioned plan proposals without opening reference designs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import backbone, load
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from decode_quadrant_plans import MIXED, evidence
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_caption_topology import MODES, create, fuse, rotate, stamp, verify, words_for

METHODS = ("joint", "caption", "shuffled", "shift")


def predict(net, x):
    net.eval()
    return torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()


def context(data, serial, plain, features, words, root):
    _, x, cfg = backbone(features, data, serial, plain, "val")
    settings = stamp(data, plain, cfg, words, root)
    info = verify(root, settings, cfg, False)
    folder = root / "caption_topology_fit/all"
    prev, idx = inputs(root / "plans", "all", "plan_conditional_links")
    if not (
        len(x) == 500
        and digest(root / "plans/all/done.json") == MIXED
        and settings["paired"] == prev["paired"]
        and settings["fit"] == prev["fit"]
    ):
        raise ValueError("Wrong split or baseline")
    old, keys, vocab = load(root.parent / "fit", data, plain, cfg, x)
    dec = Decoder(keys, vocab)
    t = words_for(words, cfg["paired"], "all", False)
    mask = t.any(1).numpy()
    logits = {"joint": predict(old, x)}
    for k in MODES:
        net = create(x.size(1), vocab)
        net.load_state_dict(
            torch.load(folder / (k + ".pt"), map_location="cpu", weights_only=True)
        )
        if info[k]["parameters"] != sum(p.numel() for p in net.parameters()):
            raise ValueError("Capacity")
        logits[k] = predict(net, fuse(x, t))
        if k == "caption":
            logits["shift"] = predict(net, fuse(x, rotate(t)))
    if not np.array_equal(logits["caption"][~mask], logits["shift"][~mask]):
        raise ValueError("A missing caption changed")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **prev["helpers"],
            **settings["helpers"],
            **signature(
                (
                    "plan_conditional_links",
                    "train_caption_topology",
                    "decode_quadrant_plans",
                    "decode_boundary_bundles",
                )
            ),
        },
        "plan": settings["plan"],
        "paired": prev["paired"],
        "baseline": MIXED,
        "fit": digest(folder / "done.json"),
    }
    return idx, dec, logits, mask, meta


@torch.no_grad()
def run(features, data, serial, plain, words, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    idx, dec, logits, mask, meta = context(data, serial, plain, features, words, root)
    out = root / "caption_topology_plans"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    files = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        original = checked(root / "plans", idx, i)["plans"]["joint"]
        available = bool(mask[i - 1])
        row = {
            "rank": i,
            "input": idx[name],
            "source": h,
            "plans": {"joint": original},
            "logits": {},
            "available": available,
        }
        evidence(dec, logits["joint"][i - 1], original)
        for k in METHODS[1:]:
            z = logits[k][i - 1]
            if k == "shift" and not available:
                plan = row["plans"]["caption"]
            else:
                plan = dec.decode(z)["joint"]
            evidence(dec, z, plan)
            row["plans"][k] = plan
            row["logits"][k] = z.tolist()
        if pilot and i in PILOT and row != checked(out, pilot, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
        if i % 25 == 0:
            print("decoded", i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "words", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
