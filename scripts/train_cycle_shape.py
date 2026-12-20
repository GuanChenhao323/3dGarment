"""Add nondimensional or metric shape cues to the frozen cyclic training recipe."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from replay_cycle_precision import PLAN
from seam_fragments import signature
from stitch_topology import structure
from torch import nn
from torch.nn import functional as F
from train_cycle_messages import SEED, Model, encode, pack, setup, targets
from train_cycle_messages import protocol as original
from visual_gather_votes import features

from sewable.gen.train import target_of

ARMS = ("shape", "metric")
FAMILIES = ("line", "quad", "cubic", "arc")


def channels(g):
    data = structure(g)
    lookup = {}
    for panel in g["panels"]:
        pts = np.asarray(panel["verts"], dtype=np.float64)
        if pts.shape != (len(panel["edges"]), 2) or not np.isfinite(pts).all():
            raise ValueError("Invalid vertices")
        low = pts.min(0)
        dims = pts.max(0) - low
        diag = max(float(np.linalg.norm(dims)), 1e-12)
        dims = np.maximum(dims / diag, 1e-4)
        aspect = math.log(dims[0] / dims[1])
        for i, edge in enumerate(panel["edges"]):
            p, q = pts[i], pts[(i + 1) % len(pts)]
            d = q - p
            length = math.hypot(*d)
            unit = d / max(length, 1e-12)
            mid = ((p + q) / 2 - low) / diag / dims - 0.5
            if edge[0] not in FAMILIES:
                raise ValueError("Unknown edge family")
            lookup[panel["name"], i] = (
                [
                    *(float(edge[0] == f) for f in FAMILIES),
                    *unit,
                    *mid,
                    aspect,
                    length / diag,
                ],
                math.log(max(length, 0.1) / 100),
            )
    extra = []
    for a, b, _ in data[1]:
        for u, v in ((a, b), (b, a)):
            local, size = lookup[u]
            extra.append([*local, size, size - lookup[v][1]])
    x, ptr, n = encode(data)
    return np.column_stack([x, np.asarray(extra, np.float32)]), ptr, n


def view(row, arm):
    x, ptr, n = row
    return x[:, : {"graph": 12, "shape": 22, "metric": 24}[arm]], ptr, n


def network(arm):
    model = Model()
    if arm == "graph":
        return model
    extra = {"shape": 10, "metric": 12}[arm]
    new = nn.Linear(12 + extra, 32)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :12].copy_(model.node.weight)
        new.bias.copy_(model.node.bias)
    model.node = new
    return model


def protocol(paired):
    return {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "base": original(paired),
        "helpers": signature(("train_cycle_messages", "replay_cycle_precision")),
    }


def load(paired, root, first=False):
    out = root / "shape_fit"
    folder = out / ("first" if first else "all")
    stamp = read(folder / "done.json")
    if (
        read(out / "protocol.json") != protocol(paired)
        or stamp["source"] != digest(out / "protocol.json")
        or stamp["n"] != (128 if first else 10000)
        or any(stamp["fits"][a]["hash"] != digest(folder / (a + ".pt")) for a in ARMS)
    ):
        raise ValueError("Changed models")
    return stamp


def run(feat, paired, root, first):
    setup()
    private(root)
    out = root / "shape_fit"
    folder = out / ("first" if first else "all")
    folder.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", protocol(paired))
    if not first:
        load(paired, root, True)
    n, epochs = (128, 2) if first else (10000, 12)
    x = torch.from_numpy(features(feat)[0][:n]).float()
    rows = []
    labels = []
    ids = set()
    for r in islice(records(paired / "program.train.jsonl"), n):
        if r["split"] != "train" or r["design_id"] in ids:
            raise ValueError("Different split")
        ids.add(r["design_id"])
        g = json.loads(target_of(r))
        rows.append(channels(g))
        labels.append(targets(g["relations"]))
        if 2 * len(labels[-1]) != len(rows[-1][0]):
            raise ValueError("Missing labels")
    total = sum(map(len, labels))
    if len(rows) != n or not first and total != 301662:
        raise ValueError("Wrong training size")
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(n) for _ in range(epochs)]
    print("training", n, total, flush=True)
    fits = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model = network(arm)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, epochs - 1, eta_min=0.0003
        )
        history = []
        for epoch, order in enumerate(orders):
            hits = 0
            avg = 0.0
            for start in range(0, n, 64):
                batch = order[start : start + 64]
                y = torch.from_numpy(np.concatenate([labels[i] for i in batch]))
                logits, amount = model(
                    x[batch], pack([view(rows[i], arm) for i in batch]), "graph"
                )
                t = y[:, 0].long()
                v = amount.gather(1, (t - 1).clamp_min(0)[:, None]).squeeze(1)
                loss = (
                    F.cross_entropy(logits, t)
                    + (
                        F.smooth_l1_loss(v, y[:, 1], beta=0.03, reduction="none")
                        * (t > 0)
                    ).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                avg += float(loss.detach()) * len(t)
                hits += int((logits.detach().argmax(1) == t).sum())
            history.append([avg / total, hits, opt.param_groups[0]["lr"]])
            print(arm, epoch + 1, round(avg / total, 5), hits, flush=True)
            if epoch + 1 < epochs:
                sched.step()
        file = folder / (arm + ".pt")
        with file.open("xb") as f:
            torch.save(model.state_dict(), f)
        fits[arm] = {"history": history, "hash": digest(file)}
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "n": n,
            "seams": total,
            "params": sum(p.numel() for p in model.parameters()),
            "fits": fits,
        },
    )
    load(paired, root, first)
    print(digest(folder / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
