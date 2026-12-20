"""Directed operations from anonymous cycles, cross-panel messages and frozen images."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from fit_stitch_address_table import config
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import structure
from torch import nn
from torch.nn import functional as F
from visual_gather_votes import FEATURES, PAIRING, features

from sewable.gen.train import target_of

PLAN = Path("docs/cyclic-messages.md")
ARMS = ("graph", "local", "dark")
SEED = 1212


def encode(data):
    sizes, seams = data
    nodes = {}
    panels = defaultdict(list)
    for a, b, f in seams:
        for u, v in ((a, b), (b, a)):
            if u in nodes or not 0 <= u[1] < sizes[u[0]] or f not in (0, 1):
                raise ValueError("Invalid endpoint")
            panels[u[0]].append(u)
            nodes[u] = len(nodes), v, int(f)
    if not nodes:
        raise ValueError("Empty plan")
    attrs = [None] * len(nodes)
    links = [None] * len(nodes)
    for h, (p, edges) in enumerate(panels.items()):
        edges.sort()
        count = Counter(nodes[u][1][0] for u in edges)
        n = len(edges)
        m = sizes[p]
        for j, u in enumerate(edges):
            i, v, f = nodes[u]
            prior = edges[j - 1]
            after = edges[(j + 1) % n]
            dst = v[0]
            attrs[i] = [
                math.log1p(n),
                math.log1p(m),
                math.log1p(len(count)),
                math.log1p(count[dst]),
                math.log1p((u[1] - prior[1] - 1) % m),
                math.log1p((after[1] - u[1] - 1) % m),
                float(nodes[prior][1][0] == dst),
                float(nodes[after][1][0] == dst),
                float(p == dst),
                float(f),
                ((v[1] - u[1]) % m) / m if p == dst else 0.0,
                n / m,
            ]
            links[i] = nodes[prior][0], nodes[after][0], h
    return np.array(attrs, np.float32), np.array(links, np.int64), len(panels)


def pack(items):
    n = sum(len(x) for x, _, _ in items)
    ptr = np.empty((n, 4), np.int64)
    offset = panels = 0
    for j, (x, links, k) in enumerate(items):
        block = ptr[offset : offset + len(x)]
        block[:, :3] = links + [offset, offset, panels]
        block[:, 3] = j
        panels += k
        offset += len(x)
    ids = torch.from_numpy(ptr.T.copy())
    mult = torch.bincount(ids[2], minlength=panels).float().unsqueeze(1)
    return torch.from_numpy(np.concatenate([x for x, _, _ in items])), ids, mult


def targets(seq):
    labels = []
    for v in seq:
        if v == 0:
            labels.append((0, 0.0))
        else:
            kind, side, value = v
            if kind not in ("ease", "gather") or side not in (0, 1):
                raise ValueError("Bad label")
            labels.append(
                (
                    side + (1 if kind == "ease" else 3),
                    math.log(value + int(kind == "ease")),
                )
            )
    return np.array(labels, np.float32)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Linear(1440, 32)
        self.node = nn.Linear(12, 32)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(160, 32), nn.SiLU()) for _ in range(3)
        )
        self.head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 5))

    def forward(self, images, batch, arm):
        feat, (prev, nxt, group, idx), count = batch
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        vis = self.image(
            (images if arm != "dark" else torch.zeros_like(images)) * math.sqrt(1440)
        )
        h = F.silu(self.node(feat) + vis.index_select(0, idx))
        for layer in self.layers:
            if arm == "local":
                message = torch.cat([h] * 5, 1)
            else:
                pooled = h.new_zeros(len(count), 32).index_add_(0, group, h) / count
                mate = h.reshape(-1, 2, 32).flip(1).reshape(-1, 32)
                message = torch.cat(
                    [
                        h,
                        h.index_select(0, prev),
                        h.index_select(0, nxt),
                        mate,
                        pooled.index_select(0, group),
                    ],
                    1,
                )
            h = h + layer(message)
        pair = h.reshape(-1, 2, 32)
        z = self.head(torch.cat([pair, pair.flip(1)], 2))
        logits = torch.cat(
            [z[:, :, 0].mean(1, keepdim=True), z[:, :, 1], z[:, :, 2]], 1
        )
        amount = torch.cat([z[:, :, 3], z[:, :, 4]], 1)
        return logits, amount


def decode(logits, amount):
    if not (torch.isfinite(logits).all() and torch.isfinite(amount).all()):
        raise ValueError("Non-finite predictions")
    pred = logits.argmax(1).tolist()
    vals = amount.tolist()
    out = []
    for k, score, raw in zip(pred, logits.tolist(), vals, strict=True):
        if not k or abs(score[k] - score[1 + ((k - 1) ^ 1)]) <= 1e-6:
            out.append(0)
        else:
            v = math.exp(min(3, raw[k - 1]))
            out.append(
                [
                    "ease" if k < 3 else "gather",
                    (k - 1) % 2,
                    min(0.5, max(0.0, v - 1)) if k < 3 else max(1.1, v),
                ]
            )
    return out


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def protocol(paired):
    cfg = config(paired)
    if cfg["paired"] != PAIRING:
        raise ValueError("Wrong cohort")
    return {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "training": cfg,
        "features": FEATURES,
        "seed": SEED,
        "torch": str(torch.__version__),
        "helpers": signature(
            (
                "audit_stitch_novelty",
                "stitch_topology",
                "visual_gather_votes",
                "fit_stitch_address_table",
                "mate_image_features",
            )
        ),
    }


def load(paired, root, first=False):
    out = root / "cycle_fit"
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
    out = root / "cycle_fit"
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
        rows.append(encode(structure(g)))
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
        model = Model()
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
                logits, amount = model(x[batch], pack([rows[i] for i in batch]), arm)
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
