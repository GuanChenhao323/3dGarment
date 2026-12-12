"""Factor sewing actions from unstitched gaps before training, including isolated panels."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_model import Anonymous, reverse
from anonymous_pattern import END, FREE, NEXT, PAD, START, advance, context
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash

MODES = ("dense", "ports", "gaps")
MAX_GAP = 5


def step(state, token):
    if token == FREE:
        raise ValueError("Explicit free edge in sewing stream")
    if token in (NEXT, END):
        panel, _, live, closed = state
        state = (panel, 3, live, closed)
    return advance(state, token)


def trajectory(tokens):
    state = (0, 0, 0, 0)
    rows = []
    for t in tokens:
        if state is None:
            raise ValueError("Trailing event")
        rows.append([t, *state[:3]])
        state = step(state, t)
    if state is not None:
        raise ValueError("Incomplete sewing stream")
    return rows


def expand(events, gaps):
    result = []
    for t, g in zip(events, gaps, strict=True):
        if t == FREE or g < 0:
            raise ValueError("Invalid gap")
        result.extend([FREE] * g)
        result.append(t)
    context(result)
    return result


def factor(tokens):
    context(tokens)
    gaps = []
    events = []
    n = 0
    for token in tokens:
        if token == FREE:
            n += 1
        else:
            gaps.append(n)
            events.append(token)
            n = 0
    if expand(events, gaps) != tokens:
        raise ValueError("Plan lost")
    return events, gaps


def prepare(data, small):
    f = data / "shapes.npz"
    if digest(f) != read(data / "protocol.json")["files"][f.name]:
        raise ValueError("Changed geometry")
    with np.load(f, allow_pickle=False) as a:
        steps, offsets = a["steps"], a["offsets"]
    if len(offsets) != 10001 or offsets[-1] != len(steps):
        raise ValueError("Invalid rows")
    if small:
        offsets = offsets[:129]
    dense = []
    ports = []
    for a, b in pairwise(offsets):
        seq = steps[a:b, :4]
        events, gaps = factor(seq[:, 0].tolist())
        if max(gaps) > MAX_GAP:
            raise ValueError("Out of range gaps")
        dense.append(torch.from_numpy(seq).long())
        ports.append(
            torch.tensor(
                [r + [g] for r, g in zip(trajectory(events), gaps, strict=True)],
                dtype=torch.long,
            )
        )
    return offsets, dense, ports


class Plan(Anonymous):
    def __init__(self, n, gaps=False):
        super().__init__(n)
        del self.fuse, self.intent, self.drawing
        self.gaps = gaps
        if gaps:
            del self.next_event
            self.gap = nn.Sequential(
                nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, MAX_GAP + 1)
            )
        else:
            del self.backward_plan

    def forward(self, x, rows, lens):
        t = rows[:, :, 0]
        token = t if self.gaps else F.pad(t[:, :-1], (1, 0), value=START)
        emb = self.features(self.image(x), token, rows[:, :, 1:4])
        h, _ = self.forward_plan(emb)
        if not self.gaps:
            return self.next_event(h)
        back, _ = self.backward_plan(reverse(emb, lens))
        return self.gap(torch.cat((h, reverse(back, lens)), 2))


def fit(mode, x, records, offsets, orders, out):
    path = out / (mode + ".pt")
    proof = out / (mode + ".json")
    stamp = digest(out / "protocol.json")
    if proof.exists():
        old = read(proof)
        if (
            old["source"] != stamp
            or old["weights"] != digest(path)
            or len(old["epochs"]) != len(orders)
        ):
            raise ValueError("Bad checkpoint")
        return
    torch.manual_seed(SEED)
    model = Plan(x.shape[1], mode == "gaps")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, expected in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != expected:
            raise ValueError("Changed schedule")
        total = n = 0
        for idx in chunks:
            examples = [records[i] for i in idx]
            lens = torch.tensor(list(map(len, examples)))
            rows = nn.utils.rnn.pad_sequence(examples, batch_first=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x[idx], rows, lens)
            mask = rows[:, :, 0] != PAD
            y = rows[:, :, 4 if mode == "gaps" else 0][mask]
            loss = F.cross_entropy(logits[mask], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(y)
            n += len(y)
        sched.step()
        if n != sum(map(len, records)):
            raise ValueError("Missing event")
        history.append({"n": n, "loss": total / n, "steps": len(chunks)})
        print(mode, epoch + 1, n, round(total / n, 5), flush=True)
    torch.save(model.state_dict(), path)
    record_json(
        proof,
        {
            "mode": mode,
            "source": stamp,
            "weights": digest(path),
            "epochs": history,
            "parameters": sum(t.numel() for t in model.parameters()),
        },
    )


def helpers():
    return signature(
        (
            "train_port_stream",
            "train_anonymous",
            "train_pair_readout",
            "train_remaining_counts",
            "anonymous_model",
            "anonymous_pattern",
        )
    )


def run(features, data, serial, plain, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18:
        raise ValueError("Wrong features")
    offsets, dense, ports = prepare(data, small)
    orders = (
        cfg["orders"]
        if not small
        else [order_hash(batches(offsets, i)) for i in range(2)]
    )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(plain / "done.json"),
            "helpers": helpers(),
            "small": small,
            "n": len(dense),
            "orders": orders,
        },
    )
    files = {}
    for m in MODES:
        fit(m, x, dense if m == "dense" else ports, offsets, orders, out)
        files[m] = digest(out / (m + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(dense), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
