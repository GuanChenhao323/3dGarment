"""Matched class generation by edges or mixed literal and panel sequences."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, NEXT, OPEN, PAD
from audit_panel_words import expand, vocabulary, words
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_joint_assignment import nll
from train_pair_readout import backbone
from train_port_stream import Plan
from train_position_stream import prepare
from train_position_stream import sources as earlier
from train_remaining_counts import order_hash

STREAMS = ("edge", "mixed")
RATE = 0.2


def sources():
    return {**earlier(), **signature(("train_panel_sequence", "audit_panel_words"))}


class PanelPlan(Plan):
    def __init__(self, n, size):
        super().__init__(n)
        self.action = nn.Embedding(size, 32, padding_idx=PAD)
        self.next_event = nn.Linear(96, size)


def examples(ws, lexicon):
    live = 0
    rows = []
    for j, w in enumerate(ws):
        panel = (lexicon[w], j, 0, live)
        literal = []
        for i, t in enumerate(w):
            literal.append((t, j, i, live))
            live += int(t == OPEN) - int(t == CLOSE)
        literal.append((NEXT, j, len(w), live))
        rows.append((panel, literal))
    if live:
        raise ValueError("Unclosed word stream")
    return rows


def encode(rows, flags):
    seq = []
    for (panel, literal), flag in zip(rows, flags, strict=True):
        if flag:
            seq.extend(literal)
        else:
            seq.append(panel)
    seq.append((END, len(rows), 0, 0))
    return torch.tensor(seq, dtype=torch.long)


def scheduled(records, mode, epoch):
    if mode not in STREAMS:
        raise ValueError("Unknown arm")
    rng = np.random.default_rng(SEED + epoch)
    flags = rng.random(sum(map(len, records))) < (RATE if mode == "mixed" else 1.0)
    result = []
    i = 0
    for rows in records:
        result.append(encode(rows, flags[i : i + len(rows)]))
        i += len(rows)
    return result, int(flags.sum())


def prepare_words(data, small):
    offsets, streams = prepare(data, small)
    items = [words(r[:, 0].tolist()) for r in streams["classes"]]
    lexicon = vocabulary(items, 1)
    if not small and len(lexicon) != 937:
        raise ValueError("Changed training set")
    reverse = {v: k for k, v in lexicon.items()}
    records = [examples(ws, lexicon) for ws in items]
    for r, t in zip(records, streams["classes"], strict=True):
        for use_edges in (True, False):
            a = encode(r, [use_edges] * len(r))
            if expand(a[:, 0].tolist(), reverse) != t[:, 0].tolist():
                raise ValueError("Class loss")
    return offsets, records, list(lexicon)


def train(m, x, records, offsets, orders, out, size):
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
    net = PanelPlan(x.size(1), size).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        current, literals = scheduled(records, m, epoch)
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Changed training order")
        running = n = 0
        for idx in chunks:
            examples = [current[i] for i in idx]
            rows = nn.utils.rnn.pad_sequence(examples, batch_first=True).to(x.device)
            opt.zero_grad(set_to_none=True)
            logits = net(x[idx], rows, None)
            y = rows[:, :, 0]
            loss = nll(logits, y.masked_fill(y == PAD, -1))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            count = sum(map(len, examples))
            running += float(loss.detach()) * count
            n += count
        if n != sum(map(len, current)) or (
            m == "edge" and n != offsets[-1] + len(records)
        ):
            raise ValueError("Missing event")
        sched.step()
        history.append(
            {"loss": running / n, "events": n, "literal": literals, "epoch": epoch + 1}
        )
        print(m, epoch + 1, n, round(running / n, 6), flush=True)
    torch.save(net.cpu().state_dict(), ck)
    record_json(
        proof,
        {
            "mode": m,
            "source": src,
            "history": history,
            "weights": digest(ck),
            "parameters": sum(p.numel() for p in net.parameters()),
        },
    )


def run(features, data, serial, plain, out, small, cuda):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18 or cfg["pilot"]:
        raise ValueError("Unexpected split")
    offsets, records, lexicon = prepare_words(data, small)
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
            "words": lexicon,
            "rate": RATE,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if cuda else "cpu",
        },
    )
    files = {}
    for m in STREAMS:
        train(m, x, records, offsets, orders, out, CLOSE + 1 + len(lexicon))
        files[m] = digest(out / (m + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    run(**vars(ap.parse_args()))
