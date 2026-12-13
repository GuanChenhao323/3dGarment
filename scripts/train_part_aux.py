"""Train an image-driven stitch decoder with training-only panel labels."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import torch
from anonymous_pattern import END, NEXT, PAD, START, plan
from audit_stitch_novelty import records as designs
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_joint_assignment import nll
from train_pair_readout import backbone
from train_port_stream import Plan
from train_position_stream import prepare
from train_position_stream import sources as earlier
from train_remaining_counts import order_hash

from sewable.gen.train import target_of

WEIGHTS = {
    "plain": [0.0, 0.0],
    "both": [0.05, 0.05],
    "identity": [0.1, 0.0],
    "degree": [0.0, 0.1],
}
STREAMS = tuple(WEIGHTS)


def sources():
    return {
        **earlier(),
        **signature(("train_part_aux", "audit_stitch_novelty", "edge_program")),
    }


def panel_labels(obj, tokens):
    names = [p["name"] for p in obj["panels"]]
    ids, links, _ = plan(tokens)
    if names != sorted(set(names)) or len(names) != len(ids):
        raise ValueError("Invalid roster")
    lookup = dict(zip(names, ids, strict=True))
    expected = sorted(
        [[lookup[a], i], [lookup[b], j], f] for (a, i), (b, j), f in obj["stitches"]
    )
    if expected != links:
        raise ValueError("Mismatched actions")
    degree = Counter(k for a, b, _ in obj["stitches"] for k, _ in (a, b))
    result = []
    pos = 0
    for p in obj["panels"]:
        k = p["name"]
        result.append((pos, k, degree[k]))
        pos += len(p["edges"])
        if tokens[pos] not in (NEXT, END):
            raise ValueError("Mismatched boundary")
        pos += 1
    if pos != len(tokens):
        raise ValueError("Wrong length")
    return result


def enrich(paired, items, cfg):
    f = paired / "geometry.train.jsonl"
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or digest(f) != read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Wrong source")
    labels = [
        panel_labels(json.loads(target_of(r)), x[:, 0].tolist())
        for r, x in zip(islice(designs(f), len(items)), items, strict=True)
    ]
    names = sorted({k for v in labels for _, k, _ in v})
    lookup = {k: i for i, k in enumerate(names)}
    degrees = max(n for v in labels for _, _, n in v) + 1
    data = []
    for x, v in zip(items, labels, strict=True):
        y = torch.full((len(x), 2), -1)
        for j, k, n in v:
            if x[j, 2] != 0:
                raise ValueError("Misplaced target")
            y[j, 0] = lookup[k]
            y[j, 1] = n
        data.append(torch.cat((x, y), 1))
    return data, names, degrees, sum(map(len, labels))


def states(net, x, rows):
    prev = F.pad(rows[:, :-1, 0], (1, 0), value=START)
    return net.forward_plan(net.features(net.image(x), prev, rows[:, :, 1:4]))[0]


def objective(net, aux, x, rows, mode):
    h = states(net, x, rows)
    y = rows[:, :, 0]
    main = nll(net.next_event(h), y.masked_fill(y == PAD, -1))
    loss = main
    stats = [main.detach()]
    for j, weight in enumerate(WEIGHTS[mode]):
        label = rows[:, :, 4 + j].masked_fill(y == PAD, -1)
        term = nll(aux[j](h), label)
        if weight:
            loss = loss + weight * term
        stats.append(term.detach())
    return loss, torch.stack(stats)


def train(m, x, records, offsets, orders, out, widths):
    src = digest(out / "protocol.json")
    ck = out / (m + ".pt")
    proof = out / (m + ".json")
    if proof.exists():
        prev = read(proof)
        if (
            prev["source"] != src
            or prev["weights"] != digest(ck)
            or len(prev["history"]) != len(orders)
            or prev["mode"] != m
        ):
            raise ValueError("Incomplete model")
        return
    torch.manual_seed(SEED)
    net = Plan(x.size(1)).to(x.device)
    aux = nn.ModuleList(nn.Linear(96, w) for w in widths).to(x.device)
    params = list(net.parameters()) + list(aux.parameters())
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Changed training order")
        running = n = 0
        track = torch.zeros(3, device=x.device)
        count_panels = 0
        for idx in chunks:
            examples = [records[i] for i in idx]
            rows = nn.utils.rnn.pad_sequence(examples, batch_first=True).to(x.device)
            opt.zero_grad(set_to_none=True)
            loss, stats = objective(net, aux, x[idx], rows, m)
            track += stats
            count_panels += int(((rows[:, :, 4] >= 0) & (rows[:, :, 0] != PAD)).sum())
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            count = sum(map(len, examples))
            running += float(loss.detach()) * count
            n += count
        if n != offsets[-1]:
            raise ValueError("Missing event")
        sched.step()
        history.append(
            {
                "loss": running / n,
                "events": n,
                "epoch": epoch + 1,
                "panels": count_panels,
                "batch_means": (track / len(chunks)).tolist(),
            }
        )
        print(m, epoch + 1, n, round(running / n, 6), flush=True)
    torch.save(net.cpu().state_dict(), ck)
    side = out / (m + ".aux.pt")
    torch.save(aux.cpu().state_dict(), side)
    record_json(
        proof,
        {
            "mode": m,
            "source": src,
            "history": history,
            "weights": digest(ck),
            "parameters": sum(p.numel() for p in net.parameters()),
            "aux": digest(side),
            "extra": sum(p.numel() for p in aux.parameters()),
        },
    )


def run(features, data, serial, plain, paired, out, small, cuda):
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
    records, names, degrees, count = enrich(paired, blocks["dense"], cfg)
    del blocks
    if not small and count != 109440:
        raise ValueError("Wrong number of panels")
    print("training", len(records), len(names), degrees, count, flush=True)
    orders = (
        cfg["orders"]
        if not small
        else [order_hash(batches(offsets, i)) for i in range(2)]
    )
    if cuda:
        x = x.cuda()
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(plain / "done.json"),
            "helpers": sources(),
            "orders": orders,
            "small": small,
            "n": len(offsets) - 1,
            "paired": cfg["paired"],
            "seed": SEED,
            "names": names,
            "degrees": degrees,
            "count": count,
            "weights": WEIGHTS,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if cuda else "cpu",
        },
    )
    files = {}
    for m in STREAMS:
        train(m, x, records, offsets, orders, out, (len(names), degrees))
        files[m] = digest(out / (m + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    run(**vars(ap.parse_args()))
