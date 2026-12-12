"""Predict multiplicities of free boundary runs without changing generated sewing actions."""

import argparse
import hashlib
from itertools import groupby, pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import END, FREE, LIMIT, NEXT, context
from predict_serial_plain import render
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone, encode

ARMS = ("blind", "image")


def reduce_runs(tokens):
    context(tokens)
    starts = []
    skeleton = []
    counts = []
    start = 0
    for free, group in groupby(tokens, key=lambda a: a == FREE):
        values = list(group)
        if free:
            starts.append(len(skeleton))
            skeleton.append(FREE)
            counts.append(len(values))
        else:
            for t in values:
                if t in (END, NEXT):
                    if len(skeleton) - start < 3:
                        if not starts or starts[-1] < start:
                            raise ValueError("Short panel without a run")
                        pos = starts[-1]
                        skeleton[pos:pos] = [FREE] * (3 - len(skeleton) + start)
                    start = len(skeleton) + 1
                skeleton.append(t)
    context(skeleton)
    if expand_runs(skeleton, counts) != tokens:
        raise ValueError("Lossy reduction")
    return skeleton, starts, counts


def expand_runs(skeleton, counts):
    result = []
    i = 0
    start = 0
    for free, group in groupby(skeleton, key=lambda a: a == FREE):
        if free:
            if i >= len(counts) or counts[i] < 1:
                raise ValueError("Missing run")
            result.extend([FREE] * counts[i])
            i += 1
        else:
            for t in group:
                if t in (NEXT, END):
                    if len(result) - start < 3:
                        # A compact panel always has at least one free run in this case.
                        pos = max(
                            j for j in range(start, len(result)) if result[j] == FREE
                        )
                        result[pos:pos] = [FREE] * (3 - len(result) + start)
                    start = len(result) + 1
                result.append(t)
    if i != len(counts):
        raise ValueError("Unused counts")
    return result


@torch.no_grad()
def extract(net, x, streams):
    if len(x) != len(streams):
        raise ValueError("Unpaired images")
    records = [reduce_runs(seq) for seq in streams]
    offsets = np.cumsum([0] + [len(d[0]) for d in records])
    rows = [None] * len(records)
    for idx in batches(offsets, 0):
        lens = torch.tensor(np.diff(offsets)[idx])
        padded = torch.zeros((len(idx), int(lens.max()), 4), dtype=torch.long)
        for j, i in enumerate(idx):
            s = records[i][0]
            padded[j, : len(s)] = torch.tensor(
                [[t, *st[:3]] for t, st in zip(s, context(s), strict=True)]
            )
        for arm in ARMS:
            image = x[idx] if arm == "image" else torch.zeros_like(x[idx])
            h, _, _ = encode(net, image, padded, lens)
            for j, i in enumerate(idx):
                seq, positions, counts = records[i]
                if rows[i] is None:
                    rows[i] = {
                        "seq": seq,
                        "target": torch.tensor(counts, dtype=torch.long) - 1,
                    }
                pos = torch.tensor(positions, dtype=torch.long)
                rows[i][arm] = torch.cat(
                    [h[j, pos], h[j, (pos - 1).clamp_min(0)], h[j, pos + 1]], dim=1
                ).clone()
    return rows


def classifier(classes):
    return nn.Sequential(
        nn.LayerNorm(288), nn.Linear(288, 96), nn.SiLU(), nn.Linear(96, classes)
    )


def train(rows, offsets, orders, arm, out):
    torch.manual_seed(SEED)
    classes = 1 + int(torch.cat([r["target"] for r in rows]).max())
    head = classifier(classes)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    for epoch, stamp in enumerate(orders):
        chunks = batches(offsets, epoch)
        if hashlib.sha256(np.concatenate(chunks).tobytes()).hexdigest() != stamp:
            raise ValueError("Changed training batches")
        correct = n = 0
        for idx in chunks:
            z, y = [torch.cat([rows[i][k] for i in idx]) for k in (arm, "target")]
            if not len(y):
                continue
            opt.zero_grad(set_to_none=True)
            logits = head(z)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            n += len(y)
            correct += int((logits.argmax(-1) == y).sum())
        sch.step()
        hist.append([correct, n])
    ck = out / (arm + ".pt")
    if ck.exists():
        raise ValueError("Existing head")
    torch.save(head.state_dict(), ck)
    record_json(
        out / (arm + ".json"),
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(ck),
            "history": hist,
            "classes": classes,
        },
    )
    print(arm, len(rows), classes, hist[-1], flush=True)
    return head.eval()


@torch.no_grad()
def infer(net, x, paths, drawings, heads, out):
    ok = [i for i, d in enumerate(drawings) if d["status"] == "ok"]
    rows = extract(net, x[ok], [paths[i]["actions"] for i in ok]) if ok else []
    for m, head in heads.items():
        dest = out / m
        dest.mkdir()
        result = list(drawings)
        altered = list(paths)
        changed = overflow = 0
        for i, r in zip(ok, rows, strict=True):
            counts = (head(r[m]).argmax(1) + 1).tolist()
            seq = expand_runs(r["seq"], counts)
            if len(seq) > LIMIT:
                overflow += 1
                continue
            context(seq)
            if reduce_runs(seq)[0] != r["seq"]:
                raise ValueError("Modified sewing plan")
            if seq != paths[i]["actions"]:
                changed += 1
                altered[i] = {"status": "ok", "actions": seq}
                result[i] = render(net, x[i : i + 1], altered[i], i + 1)
        record_json(dest / "draw.json", result)
        record_json(dest / "paths.json", altered)
        record_json(
            dest / "sealed.json",
            {
                "mode": m,
                "changed": changed,
                "overflow": overflow,
                "fit": digest(out / (m + ".json")),
                "source": digest(out / "protocol.json"),
                "files": {k: digest(dest / k) for k in ("draw.json", "paths.json")},
            },
        )
        print("decoded", m, len(result), changed, overflow, flush=True)


def run(features, data, serial, plain, pred, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Changed geometry")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        steps, offsets = f["steps"], f["offsets"]
    streams = [steps[a:b, 0].tolist() for a, b in pairwise(offsets)]
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "training": cfg,
            "source": digest(plain / "done.json"),
            "base": digest(pred / "sealed.json"),
            "helpers": signature(
                (
                    "train_serial_plain",
                    "train_anonymous",
                    "anonymous_model",
                    "train_pair_readout",
                    "anonymous_pattern",
                    "predict_serial_plain",
                    "score_stitch_program",
                )
            ),
        },
    )
    rows = extract(net, x, streams)
    print("training", len(rows), flush=True)
    heads = {m: train(rows, offsets, cfg["orders"], m, out) for m in ARMS}
    del rows
    net, x, ctrl = backbone(features, data, serial, plain, "val")
    meta = read(pred / "sealed.json")
    if (
        ctrl != cfg
        or meta["fit"] != digest(plain / "done.json")
        or meta["paired"] != cfg["paired"]
        or any(
            meta["files"][f] != digest(pred / f) for f in ("paths.json", "draw.json")
        )
    ):
        raise ValueError("Changed generator")
    paths = read(pred / "paths.json")
    drawings = read(pred / "draw.json")
    if (
        paths != net.propose(x, True)
        or len(drawings) != len(x)
        or any(d["rank"] != i for i, d in enumerate(drawings, 1))
    ):
        raise ValueError("Changed predictions")
    infer(net, x, paths, drawings, heads, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "pred", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
