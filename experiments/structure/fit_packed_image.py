"""Matched image-to-edge generators with anonymous panels and ordered seam operands."""

import argparse
import itertools
from pathlib import Path

import anonymous_pattern as stream
import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from torch import nn
from torch.nn import functional as F

from experiments.structure import fit_count_prefix as prior
from experiments.structure import packed_seam_queries as codec

height = prior.height
reg = height.reg
D = codec.BUDGET
ARMS = ("plain", "program")
STUDY = "packed_image_fit"
SPEC = Path("docs/packed-image-study.md")


def targets(tokens, labels=None):
    """Remove separators, retain physical order and move any opener label to operand zero."""
    stream.context(tokens)
    n = sum(int(x >= stream.FREE) for x in tokens)
    if n > D or (labels is not None and len(tokens) != len(labels)):
        raise ValueError("Misaligned labels")
    y = np.zeros((n, 6), dtype=np.float32)
    y[:, 2] = -1
    live = []
    j = 0
    for i, t in enumerate(tokens):
        if t < stream.FREE:
            y[j - 1, 0] = 1
            continue
        if t >= stream.CLOSE:
            k, p, flags = live.pop(-(int(t) - stream.CLOSE + 1))
            side, flip = divmod(flags, 2)
            a, b = (j, k) if side else (k, j)
            y[a, 1:4] = [1, b, flip]
            y[b, 1:3] = [2, a]
            if labels is not None:
                y[a, 4:] = labels[p]
        elif t >= stream.OPEN:
            live.append((j, i, int(t) - stream.OPEN))
        j += 1
    return y


def corpus(data, paired, n, arm, cfg):
    m = read(data / "protocol.json")
    if not digest(paired / "paired.json") == cfg["paired"] == m["paired"] or m["pilot"]:
        raise ValueError("Wrong data")
    if arm not in ARMS:
        raise ValueError("Unknown objective")

    def source(file):
        if digest(data / file) != m["files"][file]:
            raise ValueError("Data drift")
        return data / file

    with np.load(source("shapes.npz"), allow_pickle=False) as z:
        offsets = z["offsets"][: n + 1]
        steps = z["steps"][: offsets[-1]]
        geom = z["values"][: offsets[-1]]
    labels = (
        np.load(source("program.npy"), allow_pickle=False) if arm == "program" else None
    )
    if (
        len(offsets) != n + 1
        or len(geom) != len(steps)
        or (labels is not None and len(labels) < len(steps))
    ):
        raise ValueError("Truncated data")
    rows = []
    for a, b in itertools.pairwise(offsets):
        t = steps[a:b, 0]
        rows.append(targets(t, None if labels is None else labels[a:b]))
    cuts = torch.tensor(np.cumsum([0] + list(map(len, rows))), dtype=torch.long)
    idx = steps[:, 0] >= stream.FREE
    y = torch.from_numpy(np.concatenate(rows))
    k = torch.from_numpy(steps[idx, 4]).long()
    g = torch.from_numpy(geom[idx])
    if len(y) != len(k) or not (0 <= k.min() and k.max() < 4):
        raise ValueError("Invalid edges")
    return offsets, (cuts, y, k, g)


def gather(data, idx):
    cuts, y, k, g = data
    length = cuts[idx + 1] - cuts[idx]
    span = torch.arange(int(length.max()))[None, :]
    ix = cuts[idx, None] + span
    ix[span >= length[:, None]] = 0
    return length, y[ix], k[ix], g[ix]


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            reg.Fusion(),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.count = nn.Linear(192, D - 2)
        self.mod = nn.Linear(192, 128)
        self.first = nn.Embedding(D, 64)
        self.last = nn.Embedding(D, 64)
        self.length = nn.Embedding(D + 1, 64)
        self.head = nn.Sequential(
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + 3 + 2 + 4 + 14 + 5 + 4 + 32),
        )
        self.offset = nn.Parameter(torch.zeros(2 * D - 1))

    def forward(self, x, counts=None):
        h = self.image(x)
        z = self.count(h)
        n = (z.argmax(1) + 3) if counts is None else counts
        pos = torch.arange(int(n.max()))
        rev = n[:, None] - 1 - pos
        mask = rev >= 0
        scale, shift = self.mod(h).chunk(2, 1)
        v = self.first(pos) + self.last(rev.clamp(min=0)) + self.length(n)[:, None]
        v = v * (1 + scale[:, None]) + shift[:, None]
        end, role, flip, kind, xy, op, r, u, w = self.head(v).split(
            [1, 3, 2, 4, 14, 5, 4, 16, 16], -1
        )
        mat = (u @ w.transpose(1, 2)) * 0.25 + self.offset[
            D - 1 + pos[None, :] - pos[:, None]
        ]
        return z, n, mask, end.squeeze(-1), role, flip, kind, xy, op, r, mat


def objective(out, y, k, g, arm):
    z, n, mask, end, role, flip, kind, xy, op, r, mat = out
    ce = F.cross_entropy
    first = (y[:, :, 1] == 1) & mask
    second = (y[:, :, 1] == 2) & mask
    pair = (
        ce(
            mat[first].masked_fill(~mask[:, None, :].expand_as(mat)[first], -1e6),
            y[:, :, 2][first].long(),
        )
        + ce(
            mat.transpose(1, 2)[second].masked_fill(
                ~mask[:, None, :].expand_as(mat)[second], -1e6
            ),
            y[:, :, 2][second].long(),
        )
    ) * 0.5
    losses = [
        ce(z, n - 3),
        F.binary_cross_entropy_with_logits(end[mask], y[:, :, 0][mask]),
        ce(role[mask], y[:, :, 1][mask].long()),
        ce(flip[first], y[:, :, 3][first].long()),
        pair,
        ce(kind[mask], k[mask]),
        10 * F.smooth_l1_loss(xy[mask], g[mask], beta=0.1),
    ]
    if arm == "program":
        code = y[:, :, 4][first].long()
        q = code > 0
        amount = r[first].gather(1, (code - 1).clamp_min(0)[:, None]).squeeze(1)
        error = F.smooth_l1_loss(amount, y[:, :, 5][first], beta=0.05, reduction="none")
        losses.extend(
            [ce(op[first], code), 3 * (error * q).sum() / q.sum().clamp_min(1)]
        )
    elif arm != "plain":
        raise ValueError("Unknown objective")
    return torch.stack(losses)


def protocol(root, features, tower, cells, cfg, data, arm):
    stamp = height.stamp(root, features, tower, cells, cfg)
    if read(root / "height_fit/protocol.json") != stamp:
        raise ValueError("Image drift")
    return {
        "inputs": stamp,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "codec": digest(Path(codec.__file__)),
        "data": digest(data / "protocol.json"),
        "stream": digest(Path(stream.__file__)),
        "parents": prior.HIST,
        "arm": arm,
    }


def run(
    features, data, serial, plain, paired, root, tower, cells, arm, full, published
):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    part = "all" if full else "first"
    _, parent = prior.inventory(root, part)
    n = 10000 if full else 128
    tag = protocol(root, features, tower, cells, cfg, data, arm)
    out = root / (STUDY + "_" + arm)
    if not published:
        out.mkdir(exist_ok=True)
        if not (out / "protocol.json").exists():
            record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol drift")
    h = digest(out / "protocol.json")
    if full and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing pilot")
    offsets, targets0 = corpus(data, paired, n, arm, cfg)
    x, state = reg.visual(features, tower, cells, "train", n)
    for key, a in state.items():
        p = root / "regional_fit" / part / (key + ".npy")
        if digest(p) != parent["state"][key] or not np.array_equal(
            a, np.load(p, allow_pickle=False)
        ):
            raise ValueError("Wrong normalization")
    torch.manual_seed(reg.SEED)
    model = Generator()
    initial = reg.parameters(model)
    orders = parent["orders"]
    if parent["n"] != n or len(orders) != (18 if full else 2):
        raise ValueError("Schedule drift")
    torch.manual_seed(reg.SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    print(arm, n, initial, flush=True)
    for epoch, check in enumerate(orders):
        chunks = reg.batches(offsets, epoch)
        if reg.order_hash(chunks) != check:
            raise ValueError("Order drift")
        sums = 0.0
        for batch in chunks:
            idx = np.asarray(batch)
            length, y, k, g = gather(targets0, idx)
            opt.zero_grad(set_to_none=True)
            terms = objective(model(x[idx], length), y, k, g, arm)
            terms.sum().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sums = sums + terms.detach().double().numpy() * len(idx)
        sched.step()
        hist.append((sums / n).tolist())
        print(arm, epoch + 1, np.round(sums / n, 4).tolist(), flush=True)
    path = out / part
    ck = path / "packed.pt"
    summary = {
        "source": h,
        "arm": arm,
        "initial": initial,
        "final": reg.parameters(model),
        "n": n,
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": hist,
    }
    if not published:
        path.mkdir(exist_ok=True)
        tmp = ck.with_suffix(".pending")
        try:
            with tmp.open("xb") as f:
                torch.save(model.state_dict(), f)
            tmp.replace(ck)
        finally:
            tmp.unlink(missing_ok=True)
        record_json(path / "done.json", {**summary, "checkpoint": digest(ck)})
    if read(path / "done.json") != {**summary, "checkpoint": digest(ck)}:
        raise ValueError("Fit replay drift")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    if reg.parameters(model) != summary["final"]:
        raise ValueError("Invalid weights")
    print(STUDY + "_" + arm, part, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in height.ARGS:
        p.add_argument(name, type=Path)
    p.add_argument("arm", choices=ARMS)
    for name in ("--full", "--published"):
        p.add_argument(name, action="store_true")
    run(**vars(p.parse_args()))
