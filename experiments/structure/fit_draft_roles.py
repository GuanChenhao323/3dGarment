"""Fit matched, endpoint-equivariant seam classifiers on predicted geometry."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from torch import nn
from torch.nn import functional as F

from experiments.structure import draft_role_graphs as src

STUDY = "draft_role_fit"
ARMS = ("pair", "proxy", "graph")
SEED = 437
SOURCE = "997289a51a486013ab632d69c15a40898f0c52337d4cd8b39e2028ef0e3f4e64"
CFG = {
    "seed": SEED,
    "epochs": 10,
    "batch": 96,
    "width": 32,
    "rounds": 2,
    "lr": 0.003,
    "final": 0.0003,
    "decay": 0.01,
    "clip": 2.0,
    "aux": 1.0,
}


class Reader(nn.Module):
    def __init__(self, connected):
        super().__init__()
        self.connected = connected
        d = CFG["width"]
        self.inp = nn.Sequential(nn.Linear(19, d), nn.SiLU())
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(4 * d, d), nn.LayerNorm(d), nn.SiLU())
            for _ in range(CFG["rounds"])
        )
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 6))

    @staticmethod
    def other(x):
        return x.view(-1, 2, x.shape[1]).flip(1).flatten(0, 1)

    def forward(self, x, adj):
        h = self.inp(x)
        for layer in self.layers:
            a, b = (h[adj[:, 0]], h[adj[:, 1]]) if self.connected else (h, h)
            h = h + layer(torch.cat((h, self.other(h), a, b), 1))
        y = self.head(torch.cat((h, self.other(h)), 1)).view(-1, 2, 6)
        logits = torch.cat(
            (y[:, :, 0].mean(1, keepdim=True), y[:, :, 1:4].transpose(1, 2).flatten(1)),
            1,
        )
        cap = y[:, :, 4].sigmoid() * math.log(1.5)
        gather = math.log(1.1) + y[:, :, 5].sigmoid() * math.log(3.0 / 1.1)
        z = torch.cat(
            (
                torch.zeros_like(cap[:, :1]),
                cap,
                torch.full_like(cap, math.log(1.1)),
                gather,
            ),
            1,
        )
        return logits, z


def batch(groups, offsets):
    starts = offsets[groups]
    lengths = offsets[groups + 1] - starts
    if np.any(lengths % 2):
        raise ValueError("Split pair")
    delta = np.repeat(starts - lengths.cumsum() + lengths, lengths)
    ids = np.arange(len(delta)) + delta
    return torch.from_numpy(ids), torch.from_numpy(delta)


def dataset(folder, part):
    if digest(folder / "protocol.json") != SOURCE:
        raise ValueError("Graph source")
    receipt = read(folder / (part + ".json"))
    file = folder / (part + ".npz")
    if receipt["source"] != SOURCE or receipt["arrays"] != digest(file):
        raise ValueError("Corrupt graphs")
    with np.load(file, allow_pickle=False) as a:
        x, adj, y, offsets = [a[k] for k in ("nodes", "adj", "target", "offsets")]
    if (
        len(y) != receipt["seams"]
        or len(offsets) != receipt["n"] + 1
        or len(x) != 2 * len(y)
        or offsets[-1] != len(x)
    ):
        raise ValueError("Lost training rows")
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    std = x.std(0, dtype=np.float64).clip(0.01).astype(np.float32)
    return (
        offsets,
        torch.from_numpy(((x - mean) / std).clip(-5.0, 5.0)),
        torch.from_numpy(adj),
        torch.from_numpy(y),
        {"mean": mean, "std": std},
    )


def loss(logits, z, target):
    c = target[:, 0].long()
    v = target[:, 1]
    t = c + 2 * ((c >= 3) & (v > math.log(1.1 + 1e-6))).long()
    cls = F.cross_entropy(logits, t)
    free = (t == 1) | (t == 2) | (t > 4)
    err = F.smooth_l1_loss(
        z.gather(1, t[:, None]).flatten(),
        v.clamp_max(math.log(3.0)),
        beta=0.025,
        reduction="none",
    )
    amount = (free * err).sum() / free.sum().clamp_min(1)
    return cls + CFG["aux"] * amount


def save(path, state, published):
    if not published and not path.exists():
        with path.open("xb") as f:
            np.savez(f, **state)
    with np.load(path, allow_pickle=False) as data:
        if set(state) != set(data.files) or any(
            not np.array_equal(data[k], v) for k, v in state.items()
        ):
            raise ValueError("Fit replay drift")
    return digest(path)


def restore(folder, arm, receipt):
    path = folder / (arm + ".npz")
    if digest(path) != receipt["weights"][arm]:
        raise ValueError("Weights changed")
    net = Reader(arm != "pair")
    with np.load(path, allow_pickle=False) as f:
        state = {k: torch.from_numpy(f[k]) for k in net.state_dict()}
        mean, std = f["mean"], f["std"]
    net.load_state_dict(state)
    return net.eval(), mean, std


def run(root, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src.store.old.private(root)
    part = "all" if full else "pilot"
    folder = root / STUDY / part
    if full and read(root / STUDY / "pilot/done.json")["n"] != 128:
        raise ValueError("No pilot")
    offsets, x, adj, y, stats = dataset(root / src.STUDY, part)
    n = len(offsets) - 1
    epochs = CFG["epochs"] if full else 2
    if n != (10000 if full else 128):
        raise ValueError("Size drift")
    meta = {
        "code": digest(Path(__file__)),
        "source": SOURCE,
        "arrays": digest(root / src.STUDY / (part + ".json")),
        "spec": digest(src.SPEC),
        "cfg": CFG,
        "n": n,
        "epochs": epochs,
    }
    if not published:
        folder.mkdir(exist_ok=True, parents=True)
        record_json(folder / "protocol.json", meta)
    if read(folder / "protocol.json") != meta:
        raise ValueError("Training protocol")
    nets = {}
    for k in ARMS:
        torch.manual_seed(SEED)
        net = Reader(k != "pair")
        opt = torch.optim.AdamW(
            net.parameters(), lr=CFG["lr"], weight_decay=CFG["decay"]
        )
        nets[k] = (
            net,
            opt,
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, epochs, eta_min=CFG["final"]
            ),
        )
    for params in zip(*(v[0].parameters() for v in nets.values()), strict=True):
        if any(not torch.equal(p, params[0]) for p in params):
            raise ValueError("Different initialization")
    history = []
    for epoch in range(epochs):
        ids = np.random.default_rng(SEED + epoch).permutation(n)
        seen = 0
        sums = {k: 0.0 for k in ARMS}
        for a in range(0, n, CFG["batch"]):
            row, delta = batch(ids[a : a + CFG["batch"]], offsets)
            s = row[::2] // 2
            inputs = x[row], adj[row] - delta[:, None]
            if not torch.equal(row[inputs[1]], adj[row]):
                raise ValueError("Changed adjacency")
            for k, (net, opt, _) in nets.items():
                opt.zero_grad(set_to_none=True)
                value = loss(*net(*inputs), y[s, int(k != "proxy")])
                value.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), CFG["clip"], error_if_nonfinite=True
                )
                opt.step()
                sums[k] += float(value.detach()) * len(s)
            seen += len(s)
        if seen != len(y):
            raise ValueError("Lost examples")
        for _, _, scheduler in nets.values():
            scheduler.step()
        history.append({k: round(v / seen, 8) for k, v in sums.items()})
        print(epoch + 1, history[-1], flush=True)
    weights = {}
    for k, (net, _, _) in nets.items():
        state = {a: b.numpy() for a, b in net.state_dict().items()}
        weights[k] = save(folder / (k + ".npz"), {**state, **stats}, published)
    result = {
        "source": digest(folder / "protocol.json"),
        "weights": weights,
        "history": history,
        "n": n,
        "seams": len(y),
        "parameters": sum(p.numel() for p in net.parameters()),
    }
    out = folder / "done.json"
    if not published:
        record_json(out, result)
    if read(out) != result:
        raise ValueError("Fit drift")
    print("complete", part, result["parameters"], digest(out), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
