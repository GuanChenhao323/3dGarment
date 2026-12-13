"""Train reversible close-address codes without changing panels, masks or events."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, NEXT, OPEN, context
from predict_part_aux import restore, verify_weights
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_port_stream import Plan
from train_position_stream import prepare, sources, train
from train_remaining_counts import order_hash

VARIANTS = ("rounds", "recent")


def order(live, m, previous):
    # Indices in the ordinary reverse-chronological list, newest first.
    if m == "recent":
        return sorted(range(len(live)), key=lambda i: live[i] != previous)
    if m != "rounds":
        raise ValueError("Unknown code")
    n = Counter()
    keys = []
    for i, panel in enumerate(live):
        keys.append((n[panel], i))
        n[panel] += 1
    return [i for _, i in sorted(keys)]


def change(tokens, mode, decode=False):
    context(tokens)
    live = []
    panel = 0
    previous = None
    out = []
    for t in tokens:
        if t == NEXT:
            panel += 1
            previous = None
        elif OPEN <= t < CLOSE:
            live.insert(0, panel)
        elif t >= CLOSE:
            seq = order(live, mode, previous)
            idx = t - CLOSE
            physical = seq[idx] if decode else idx
            previous = live.pop(physical)
            t = CLOSE + (physical if decode else seq.index(idx))
        out.append(t)
    if live:
        raise ValueError("Unmatched opening")
    return out


def recode(rows, mode):
    output = []
    counts = Counter()
    for a in rows:
        t = a[:, 0].tolist()
        u = change(t, mode)
        if change(u, mode, True) != t or context(u) != context(t):
            raise ValueError("Address not reversible")
        counts["positions"] += len(t)
        counts["closes"] += sum(k >= CLOSE for k in t)
        counts["changed"] += sum(j != k for j, k in zip(t, u, strict=True))
        counts["designs"] += int(t != u)
        b = a.clone()
        b[:, 0] = torch.tensor(u)
        output.append(b)
    return output, dict(counts)


def helpers():
    return {
        **sources(),
        **signature(
            (
                "train_live_address",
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
            rows, changes[m] = recode(dense, m)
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
