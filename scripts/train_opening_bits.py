"""Replace endpoint storage order with a learned gather flag at seam opening."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, OPEN, context
from predict_part_aux import restore, verify_weights
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from seam_fragments import signature
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_port_stream import Plan
from train_position_stream import prepare, sources, train
from train_remaining_counts import order_hash

VARIANTS = ("canonical", "typed")


def recode(dense, labels, mode):
    if mode not in VARIANTS:
        raise ValueError(mode)
    output = []
    counts = Counter()
    start = 0
    for a in dense:
        t = a[:, 0].tolist()
        u = canonical(t)
        for i, k in enumerate(t):
            if OPEN <= k < CLOSE:
                label = labels[start + i]
                if label not in range(5):
                    raise ValueError("Missing training label")
                flag = int(label >= 3)
                if mode == "typed":
                    u[i] += 2 * flag
                counts["gather"] += flag
                counts["openings"] += 1
        if canonical(u) != canonical(t) or context(u) != context(t):
            raise ValueError("Changed graph")
        counts["positions"] += len(t)
        counts["changed"] += sum(j != k for j, k in zip(t, u, strict=True))
        counts["designs"] += int(t != u)
        b = a.clone()
        b[:, 0] = torch.tensor(u)
        output.append(b)
        start += len(t)
    if len(labels) != start:
        raise ValueError("Label partition")
    return output, dict(counts)


def helpers():
    return {
        **sources(),
        **signature(
            (
                "train_opening_bits",
                "probe_opening_bits",
                "anonymous_pattern",
                "predict_part_aux",
                "train_part_aux",
                "predict_position_stream",
                "edge_program",
            )
        ),
    }


def run(features, data, serial, plain, prior, out, small, cuda):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18 or cfg["pilot"]:
        raise ValueError("Unexpected split")
    offsets, blocks = prepare(data, small)
    dense = blocks["dense"]
    f = data / "program.npy"
    if digest(f) != read(data / "protocol.json")["files"][f.name]:
        raise ValueError("Changed supervision")
    labels = np.load(f, allow_pickle=False)[: offsets[-1], 0].tolist()
    orders = (
        cfg["orders"]
        if not small
        else [order_hash(batches(offsets, i)) for i in range(2)]
    )
    base = restore(prior, cfg, plain, x, small)["plain"]
    info = read(prior / "protocol.json")
    if info["orders"] != orders or info["small"] != small or info["seed"] != SEED:
        raise ValueError("Budget mismatch")
    if cuda:
        x = x.cuda()
    out.mkdir(exist_ok=True, parents=True)
    modes = ("plain", *VARIANTS) if small else VARIANTS
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "source": digest(plain / "done.json"),
            "prior": digest(prior / "done.json"),
            "orders": orders,
            "small": small,
            "n": len(dense),
            "paired": cfg["paired"],
            "program": digest(f),
            "seed": SEED,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if cuda else "cpu",
        },
    )
    files = {}
    changes = {}
    for m in modes:
        if m == "plain":
            rows = dense
        else:
            rows, changes[m] = recode(dense, labels, m)
            print(m, changes[m], flush=True)
        train(m, x, rows, offsets, orders, out)
        files[m] = digest(out / (m + ".json"))
        if m == "plain":
            check = Plan(x.size(1))
            check.load_state_dict(
                torch.load(out / "plain.pt", weights_only=True, map_location="cpu")
            )
            verify_weights(check, base)
            print("identical pilot control", flush=True)
    record_json(
        out / "done.json",
        {"source": digest(out / "protocol.json"), "files": files, "changes": changes},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    run(**vars(ap.parse_args()))
