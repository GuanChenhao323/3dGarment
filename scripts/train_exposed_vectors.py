"""Train the same vector head and swap in generated panel context after warm-up."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from expose_panel_context import anchors
from expose_panel_context import helpers as exposure
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_anonymous import SEED, batches
from train_closed_lengths import cache_rows
from train_pair_readout import backbone, encode
from train_panel_vectors import Vectors, objective, sizes, topology
from train_panel_vectors import helpers as base
from train_panel_vectors import load as control
from train_receiver import pack
from train_remaining_counts import order_hash
from train_stitch_vertex import combine
from train_stitch_vertex import features as vertex_features


def sources():
    return {
        **base(),
        **exposure(),
        **signature(
            (
                "train_panel_vectors",
                "expose_panel_context",
                "train_receiver",
                "predict_anonymous",
                "train_pair_readout",
                "predict_pair_readout",
                "train_reachable_vertex",
            )
        ),
    }


def indices(truth, guess, keep):
    if anchors(truth, guess) != keep or truth == guess:
        raise ValueError("Stale correspondence")
    a, b = [np.cumsum([0, *sizes(t)]) for t in (truth, guess)]
    src, dst = [], []
    for i, j in keep:
        if a[i + 1] - a[i] != b[j + 1] - b[j]:
            raise ValueError("Panel size")
        dst.extend(range(a[i], a[i + 1]))
        src.extend(range(b[j], b[j + 1]))
    if len(set(dst)) != len(dst) or len(set(src)) != len(src):
        raise ValueError("Not injective")
    return torch.tensor(dst, dtype=torch.long), torch.tensor(src, dtype=torch.long)


@torch.no_grad()
def swap(net, x, models, seq, cache, plans):
    ids = [i for i, p in enumerate(plans) if p["keep"]]
    used = 0
    for lo in range(0, len(ids), 32):
        batch = ids[lo : lo + 32]
        tokens = [plans[i]["actions"] for i in batch]
        n = torch.tensor(list(map(len, tokens)))
        t = torch.nn.utils.rnn.pad_sequence(
            [trajectory(v) for v in tokens], batch_first=True
        )
        h, k, v = encode(net, x[batch], t, n)
        for j, i in enumerate(batch):
            t = tokens[j]
            z, kind, vals = h[j, : len(t)], k[j, : len(t)], v[j, : len(t)]
            (local, sides), _, mask = vertex_features(z, kind, vals, t, models)
            new = combine(local, sides, "paired")
            dst, src = indices(seq[i], t, plans[i]["keep"])
            if plans[i]["i"] != i or len(dst) != plans[i]["vertices"]:
                raise ValueError("Wrong training sample")
            a, _, idx, kk, c, _, _ = cache[i]
            # Free has independent arc targets. Only complete rings change. The
            # model's local and peer messages were computed on its generated plan.
            a[dst] = new[src]
            lookup = torch.full((len(a),), -1, dtype=torch.long)
            lookup[dst] = src
            edge = lookup[idx[:, 0]]
            use = edge >= 0
            if not torch.equal(use, lookup[idx[:, 1]] >= 0):
                raise ValueError("Split ring")
            kk[use] = kind[mask].argmax(1)[edge[use]]
            c[use] = 60 * vals[mask][edge[use], 2:6].sinh()
            used += len(dst)
    return used


def run(features, data, serial, plain, relations, fit, prior, plans, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    old, short = control(prior, cfg, plain, relations, fit)
    ref = read(prior / "done.json")["history"]
    info = read(plans / "protocol.json")
    done = read(plans / "done.json")
    if (
        short != small
        or info["small"] != small
        or info["plain"] != digest(plain / "done.json")
        or info["helpers"] != exposure()
        or info["code"] != digest(Path(__file__).with_name("expose_panel_context.py"))
        or done["source"] != digest(plans / "protocol.json")
        or done["plans"] != digest(plans / "plans.json")
    ):
        raise ValueError("Different inputs")
    path = read(plans / "plans.json")
    offsets, rows = cache_rows(net, x, cfg, data, plain, relations, fit, small)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        t = f["steps"][:, 0]
    seq = [t[i:j].tolist() for i, j in pairwise(offsets)]
    counts = [sizes(a) for a in seq]
    orders = read(prior / "protocol.json")["orders"]
    if not len(rows) == len(path) == (128 if small else 10000) or len(ref) != len(
        orders
    ):
        raise ValueError("Dropped rows")
    warm = 1 if small else 6
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": sources(),
            "prior": digest(prior / "done.json"),
            "exposure": digest(plans / "done.json"),
            "warm": warm,
            "small": small,
            "orders": orders,
            "paired": cfg["paired"],
            "seed": SEED,
        },
    )
    torch.manual_seed(SEED)
    model = Vectors()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    used = 0
    for epoch, stamp in enumerate(orders):
        if epoch == warm:
            used = swap(net, x, heads(relations, plain, cfg), seq, rows, path)
            if not used or used != done["counts"]["vertices"]:
                raise ValueError("Exposure counts")
            print("exposed vertices", used, flush=True)
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != stamp:
            raise ValueError("Order")
        total = torch.zeros(4)
        n = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            top = topology([v for i in ids for v in counts[i]], idx, len(a))
            n += len(target)
            opt.zero_grad(set_to_none=True)
            loss = objective(model(a, idx, k, c, r, False, top), y, target, top[1])
            (loss[0] + 0.25 * loss[1:].sum()).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.detach()
        sched.step()
        avg = (total / len(chunks)).tolist()
        if (
            n != ref[epoch]["seams"]
            or len(chunks) != ref[epoch]["steps"]
            or (epoch < warm and avg != ref[epoch]["loss"]["free"])
        ):
            raise ValueError("Control replay mismatch")
        history.append(
            {"seams": n, "loss": avg, "vertices": used, "steps": len(chunks)}
        )
        print("epoch", epoch + 1, n, avg, flush=True)
    if all(
        torch.equal(p, q)
        for p, q in zip(model.parameters(), old["free"].parameters(), strict=True)
    ):
        raise ValueError("No effect")
    with (out / "free.pt").open("xb") as f:
        torch.save(model.state_dict(), f)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "history": history,
            "weights": digest(out / "free.pt"),
            "counts": done["counts"],
        },
    )
    print("complete", len(rows), flush=True)


def load(out, prior, cfg):
    info = read(out / "protocol.json")
    done = read(out / "done.json")
    if (
        info["code"] != digest(Path(__file__))
        or info["helpers"] != sources()
        or info["prior"] != digest(prior / "done.json")
        or info["paired"] != cfg["paired"]
        or info["small"]
        or info["orders"] != cfg["orders"]
        or len(done["history"]) != 18
        or done["source"] != digest(out / "protocol.json")
        or done["weights"] != digest(out / "free.pt")
    ):
        raise ValueError("Invalid fit")
    model = Vectors()
    model.load_state_dict(
        torch.load(out / "free.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "plans",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
