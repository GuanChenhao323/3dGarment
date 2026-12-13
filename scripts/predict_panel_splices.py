"""Propose new anonymous stitch paths by joining image-retrieved training fragments."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT, NEXT, START, context
from audit_panel_splices import parse
from direct_gather_mode import finish
from predict_anonymous import trajectory
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from seam_fragments import signature
from torch.nn import functional as F
from train_pair_readout import backbone


def cuts(seq):
    _, s = parse(seq, True)
    return [
        (j + 1, s[i + 1])
        for i, j in enumerate(k for k, t in enumerate(seq) if t == NEXT)
    ]


def combinations(ids, train, known, similarity):
    ends = {j: cuts(train[j]) for j in ids}
    seen = set()
    candidates = []
    for _, i, j in sorted(
        (-float(similarity[i]) - float(similarity[j]), i, j)
        for i in ids
        for j in ids
        if i != j
    ):
        for a, l in ends[i]:
            for b, r in ends[j]:
                if l != r or a + len(train[j]) - b > LIMIT:
                    continue
                seq = train[i][:a] + train[j][b:]
                key = tuple(canonical(seq))
                if key in known or key in seen:
                    continue
                try:
                    context(seq)
                except ValueError:
                    continue
                seen.add(key)
                candidates.append(
                    {
                        "actions": seq,
                        "left": i,
                        "right": j,
                        "prefix": a,
                        "skip": b,
                        "live": len(l),
                    }
                )
                if len(candidates) == 64:
                    return candidates
    return candidates


def logscore(net, image, seqs):
    t = torch.nn.utils.rnn.pad_sequence([trajectory(s) for s in seqs], batch_first=True)
    x = net.image(image).expand(len(t), -1)
    prev = F.pad(t[:, :-1, 0], (1, 0), value=START)
    z, _ = net.forward_plan(net.features(x, prev, t[:, :, 1:4]))
    logits = net.next_event(z)
    p = logits.log_softmax(-1).gather(2, t[:, :, :1]).squeeze(2)
    keep = t[:, :, 0] != 0
    return ((p * keep).sum(1) / keep.sum(1)).tolist()


@torch.no_grad()
def run(features, data, serial, plain, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    _, bank, cfg2 = backbone(features, data, serial, plain, "train")
    m = read(data / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 500
        or len(bank) != 10000
        or m["files"]["shapes.npz"] != digest(data / "shapes.npz")
        or cfg != cfg2
    ):
        raise ValueError("Different training data")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        t = a["steps"][:, 0]
        offsets = a["offsets"]
    train = [t[i:j].tolist() for i, j in pairwise(offsets)]
    keys = [tuple(canonical(s)) for s in train]
    known = set(keys)
    if len(keys) != 10000 or len(known) < 32:
        raise ValueError("Wrong library")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_panel_splices",
                    "probe_opening_bits",
                    "predict_anonymous",
                    "train_pair_readout",
                    "train_serial_plain",
                    "anonymous_pattern",
                    "direct_gather_mode",
                )
            ),
            "paired": cfg["paired"],
            "model": digest(plain / "done.json"),
            "data": digest(data / "protocol.json"),
            "unique": len(known),
            "sources": 32,
            "cap": 64,
        },
    )
    stamp = digest(out / "protocol.json")
    sims = F.normalize(x) @ F.normalize(bank).T
    files = {}
    for i in range(8 if first else 500):
        ids = {}
        for j in sims[i].argsort(descending=True, stable=True).tolist():
            ids.setdefault(keys[j], j)
            if len(ids) == 32:
                break
        src = list(ids.values())
        candidates = combinations(src, train, known, sims[i])
        if candidates:
            scores = logscore(net, x[i : i + 1], [a["actions"] for a in candidates])
            for a, z in zip(candidates, scores, strict=True):
                a["score"] = z
        f = out / f"case_{i + 1:03d}.json"
        record_json(
            f, {"source": stamp, "rank": i + 1, "retrieved": src, "beam": candidates}
        )
        files[f.name] = digest(f)
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
