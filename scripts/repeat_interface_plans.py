"""Change only the initialization and dropout of two matched regional training arms."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import train_interface_swaps as original
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from decode_quadrant_plans import evidence
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

SEEDS = (1214, 1215)
ARMS = ("vertical", "replay")
PLAN = Path("docs/interface-seeds.md")
FULL = "958e726c7dd50e3e8ca344820777d90b4f4102390907fa7692be176894a046a4"
FIRST = "740d2f8eb80aa50022e1c078a6c13f1e559afb0cb24a15510907a69ecec52598"


def train(x, y, m, offsets, src, folder, seed):
    meta = read(src / "done.json")
    if digest(src / "support.npz") != meta["support"]["archive"]:
        raise ValueError("Stale donors")
    with np.load(src / "support.npz", allow_pickle=False) as z:
        d = torch.from_numpy(z["donors"])
        lower = torch.from_numpy(z["lower"])
    previous = original.SEED
    if previous != 1212:
        raise ValueError("Changed schedule")
    folder.mkdir()
    try:
        # batches() reads train_anonymous.SEED. Its order hashes must still match.
        original.SEED = seed
        models = {
            k: original.fit(k, x, y, m["vocab"], offsets, m["orders"], folder, d, lower)
            for k in ARMS
        }
    finally:
        original.SEED = previous
    if seed == 1212:
        for k in ARMS:
            if (
                digest(src / f"{k}.pt") != meta["fits"][k]["weights"]
                or models[k]["history"] != meta["fits"][k]["history"]
            ):
                raise ValueError("Pilot training drift")
            a, b = [
                torch.load(p / f"{k}.pt", map_location="cpu", weights_only=True)
                for p in (src, folder)
            ]
            if a.keys() != b.keys() or any(not torch.equal(a[t], b[t]) for t in a):
                raise ValueError("Pilot weights drift")
    return models


@torch.no_grad()
def decode(root, features, tower, folder, stamp):
    x, m, _ = original.local(root, features, tower, "val")
    keys = list(map(tuple, m["keys"]))
    dec = Decoder(keys, m["vocab"])
    src = root / "swap_plans"
    prev, idx = inputs(src, "all", "decode_interface_swaps")
    if prev["fit"] != FULL:
        raise ValueError("Changed original")
    meta = read(folder / "all/done.json")
    logits = {}
    for seed in SEEDS:
        for k in ARMS:
            path = folder / "all" / str(seed) / f"{k}.pt"
            if digest(path) != meta["fits"][str(seed)][k]["weights"]:
                raise ValueError("Different models")
            model = original.Slots(1440, m["vocab"])
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            model.eval()
            logits[f"{k}_{seed}"] = torch.cat(
                (model.net(x[:112]), model.net(x[112:]))
            ).numpy()
    receipt = {
        **stamp,
        "fit": digest(folder / "all/done.json"),
        "plans": digest(src / "all/done.json"),
    }
    for first in (True, False):
        rows = []
        for i in PILOT if first else range(1, 501):
            checked(src, idx, i)
            r = {
                "rank": i,
                "input": idx[f"case_{i:03d}.json"],
                "plans": {},
                "logits": {},
            }
            for k, a in logits.items():
                z = a[i - 1]
                p = dec.decode(z)["joint"]
                evidence(dec, z, p)
                r["plans"][k] = p
                r["logits"][k] = z.tolist()
            rows.append(r)
            if i % 50 == 0:
                print("repeat", i, flush=True)
        seal(root / "swap_seed_plans", receipt, rows, first)


def run(features, data, serial, plain, paired, tower, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = root / "swap_fit"
    _, _, cfg = original.backbone(features, data, serial, plain, "train")
    x, m, _ = original.local(root, features, tower, "train", first)
    p = read(src / "protocol.json")
    keys, vocab, y, offsets = original.train_rows(data, paired, cfg, len(x))
    if not (
        json.loads(json.dumps([keys, vocab])) == [m["keys"], m["vocab"]]
        and p["code"] == digest(Path(original.__file__))
        and p["helpers"] == signature(p["helpers"])
        and p["paired"] == cfg["paired"]
        and digest(src / "all/done.json") == FULL
        and digest(src / "first/done.json") == FIRST
    ):
        raise ValueError("Wrong training control")
    out = root / "swap_seed_fit"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **p["helpers"],
            **signature(
                (
                    "train_interface_swaps",
                    "decode_interface_swaps",
                    "decode_quadrant_plans",
                    "decode_boundary_bundles",
                    "marginal_draw",
                )
            ),
        },
        "original": FULL,
        "pilot": FIRST,
        "plan": digest(PLAN),
        "paired": cfg["paired"],
    }
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing weight check")
    part = "first" if first else "all"
    folder = out / part
    folder.mkdir()
    fits = {
        str(s): train(x, y, m, offsets, src / part, folder / str(s), s)
        for s in ((1212,) if first else SEEDS)
    }
    record_json(folder / "done.json", {"source": h, "fits": fits})
    if first:
        print("Original weights and histories reproduced")
    else:
        decode(root, features, tower, out, stamp)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "tower", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
