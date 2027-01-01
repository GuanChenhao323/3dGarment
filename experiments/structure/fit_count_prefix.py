"""Image-conditioned structural and operation counts for the spatial generator."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from torch import nn

from experiments.structure import train_height_routing as height

reg = height.reg
SPEC = Path("docs/predicted-count-prefix.md")
STUDY = "count_prefix_fit"
HIST = {
    "first": "30a56ff7ceefe188a24dc53ce7467534e4206ac3d5d33880913a6cccec880763",
    "all": "5604f9cbde30b0f753a97a2a50ed18768871e71b2d7734ab20cb7b2053849872",
}


def contributions(keys, vocab, bank):
    rows = []
    for k, opts in zip(keys, vocab, strict=True):
        for option in opts:
            rows.append((k, option))
    totals = []
    for (k, v), entries in zip(rows, bank, strict=True):
        if len(k) == 1 or not v:
            if entries:
                raise ValueError("Unexpected refinements")
            totals.append([int(len(k) == 1 and bool(v)), 0, 0, 0, 0])
        else:
            if not entries:
                raise ValueError("Missing seam refinements")
            for codes, _, _ in entries:
                if len(codes) != len(v) or any(c not in range(7) for c in codes):
                    raise ValueError("Invalid operation codes")
                totals.append(
                    [
                        0,
                        len(v),
                        int(k[0] != k[1]),
                        sum(c in (1, 2) for c in codes),
                        sum(c >= 3 for c in codes),
                    ]
                )
    return torch.tensor(totals, dtype=torch.long)


def choices(logits, counts):
    # Class IDs follow lexicographic order. Structural mass includes every extension.
    keys, idx = torch.unique(counts[:, :3], sorted=True, return_inverse=True, dim=0)
    if len(keys) < 4:
        raise ValueError("Not enough triples")
    rank = torch.argsort(logits, dim=1, descending=True, stable=True)
    probs = logits.double().softmax(1)
    masses = probs.new_zeros((len(logits), len(keys))).scatter_add_(
        1, idx.expand_as(probs), probs
    )
    triples = torch.argsort(masses, dim=1, descending=True, stable=True)[:, :4]
    match = idx[rank][:, None, :] == triples[:, :, None]
    best = rank.gather(1, match.to(torch.long).argmax(2))
    return {"expanded": best, "five": rank[:, :4]}


class Generator(nn.Module):
    def __init__(self, width, bands, counts):
        super().__init__()
        self.spatial = height.network(width, bands, "height")
        self.counts = counts
        self.prefix = nn.ModuleList(
            [nn.Embedding(int(n) + 1, 384) for n in counts.amax(0)]
        )
        for p in self.prefix:
            nn.init.normal_(p.weight, std=0.08)
        self.classifier = nn.Sequential(
            nn.LayerNorm(384), nn.SiLU(), nn.Linear(384, len(counts))
        )

    def image(self, x):
        return self.spatial.net.global_net[0](x)

    def layout(self, x, h, codes, lengths):
        offsets = torch.stack(
            [e(codes[:, j]) for j, e in enumerate(self.prefix)], dim=1
        )
        keep = torch.arange(5)[None, :] < lengths[:, None]
        hidden = h + (keep[:, :, None] * offsets).sum(1)
        layer = self.spatial.net
        return layer.global_net[1:](hidden) + layer.local(x)

    def losses(self, x, y, c, extent):
        h = self.image(x)
        pred = self.classifier(h)
        z = self.layout(x, h, self.counts[c], extent)
        group = self.spatial.group.expand(len(x), -1)
        peak = torch.full(y.shape, -torch.inf).scatter_reduce_(
            1, group, z.detach(), "amax"
        )
        logits = z - peak.gather(1, group)
        mass = torch.zeros_like(peak).scatter_add_(1, group, logits.exp())
        return (mass.log() - logits.gather(1, y)).sum(
            1
        ).mean(), nn.functional.cross_entropy(pred, c)


def inventory(root, part):
    f = root / height.STUDY / part / "done.json"
    if digest(f) != HIST[part]:
        raise ValueError("Unsealed Height source")
    parent = read(f)
    m = read(root / "regional_fit" / part / "done.json")
    if m["state"] != parent["state"] or len(m["width"]) != len(parent["bands"]):
        raise ValueError("Wrong inputs")
    return m, parent


def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    part = "all" if full else "first"
    m, parent = inventory(root, part)
    n = parent["n"]
    if n != (10000 if full else 128):
        raise ValueError("Changed corpus")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": height.stamp(root, features, tower, cells, cfg),
        "models": HIST,
        "height": digest(Path(height.__file__)),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        if not (out / "protocol.json").exists():
            record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol drift")
    h = digest(out / "protocol.json")
    if full and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing pilot")
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Labels changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as shap:
        bank, width, ids, t, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            shap["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if reg.compact([keys, vocab, bank, width, ids.tolist(), stats]) != reg.compact(
        [m[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")]
    ):
        raise ValueError("Changed vocabulary")
    target = t["typed"]
    totals = contributions(keys, vocab, bank)[target].sum(1)
    if (
        totals[:, 1].sum().item() != stats["stitches"]
        or (totals[:, 3:].sum(1) > totals[:, 1]).any()
    ):
        raise ValueError("Wrong counts")
    codebook, labels = torch.unique(totals, dim=0, sorted=True, return_inverse=True)
    if codebook.tolist() != sorted(codebook.tolist()) or not torch.equal(
        codebook[labels], totals
    ):
        raise ValueError("Code alignment")
    x, state = reg.visual(features, tower, cells, "train", n)
    if any(
        not np.array_equal(
            a, np.load(root / "regional_fit" / part / (k + ".npy"), allow_pickle=False)
        )
        for k, a in state.items()
    ):
        raise ValueError("Different normalization")
    torch.manual_seed(reg.SEED)
    model = Generator(width, parent["bands"], codebook)
    initial = reg.parameters(model.spatial)
    if initial != parent["fits"]["height"]["initial"]:
        raise ValueError("Initialization drift")
    hist = []
    orders = parent["orders"]
    if len(orders) != (18 if full else 2):
        raise ValueError("Training budget")
    torch.manual_seed(reg.SEED)
    gen = torch.Generator().manual_seed(5102)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    print(n, len(codebook), stats["stitches"], flush=True)
    for epoch, check in enumerate(orders):
        chunks = reg.batches(offsets, epoch)
        if reg.order_hash(chunks) != check:
            raise ValueError("Changed training order")
        loss = np.zeros(2)
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            extent = torch.tensor([0, 3, 5])[
                torch.randint(3, (len(idx),), generator=gen)
            ]
            a, b = model.losses(x[idx], target[idx], labels[idx], extent)
            (a + b).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss += np.array([a.item(), b.item()]) * len(idx)
        sched.step()
        hist.append((loss / n).tolist())
        print(epoch + 1, hist[-1], flush=True)
    path = out / part
    ckpt = path / "prefix.pt"
    result = {
        "source": h,
        "n": n,
        "classes": codebook.tolist(),
        "initial": initial,
        "parameters": sum(p.numel() for p in model.parameters()),
        "loss": hist,
        "final": reg.parameters(model),
    }
    if not published:
        path.mkdir(exist_ok=True)
        tmp = ckpt.with_suffix(".pending")
        try:
            with tmp.open("xb") as stream:
                torch.save(model.state_dict(), stream)
            tmp.replace(ckpt)
        finally:
            tmp.unlink(missing_ok=True)
        record_json(path / "done.json", {**result, "checkpoint": digest(ckpt)})
    if read(path / "done.json") != {**result, "checkpoint": digest(ckpt)}:
        raise ValueError("Fit replay drift")
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    if reg.parameters(model) != result["final"]:
        raise ValueError("Invalid fitted weights")
    print(STUDY, part, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in height.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
