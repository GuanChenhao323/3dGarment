"""Learn one decision for all variable gather commands on a garment."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from torch import nn

from experiments.structure import predict_shared_intervals as old

source = old.source
STUDY = "design_action_fit"
SPEC = Path("docs/design-gather-actions.md")
GRID = old.fit.GRID
SEED = 334
ARMS = old.fit.ARMS


def encoder(n):
    return nn.Sequential(nn.Linear(n, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.2))


class ActionNet(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.image = encoder(1440)
        self.layout = encoder(size)
        self.read = nn.Sequential(
            nn.Linear(288, 128), nn.GELU(), nn.Linear(128, len(GRID) + 1)
        )

    def forward(self, x, groups):
        h = self.image(x)
        g = self.layout(groups)
        return self.read(torch.cat((h, g, h * g), dim=1))


def bank_path(root):
    d = root / "regional_fit/all/done.json"
    if digest(d) != source.pred.dec.FIT:
        raise ValueError("Unexpected median bank")
    return d


def medians(bank, groups):
    vocab = [q for block in bank["vocab"] for q in block]
    out = {}
    for key in groups:
        h, j, r = map(int, key.split("_"))
        types, logs, _ = bank["bank"][h][j]
        values = {
            old.axis.code(c, logs[s])[2]
            for s, c in enumerate(types)
            if c in (5, 6) and source.vote.donor(c, vocab[h][s][2]) == r
        }
        if len(values) != 1:
            raise ValueError("Need one original amount per group")
        out[key] = values.pop()
    return out


def targets(groups, n, baseline):
    layout = np.zeros((n, len(groups)), dtype=np.bool_)
    keep = np.ones(n, dtype=np.bool_)
    lower = np.full(n, 1.1)
    upper = np.full(n, 3.0)
    for j, k in enumerate(sorted(groups)):
        for i, (lo, hi) in zip(groups[k]["ids"], groups[k]["intervals"], strict=True):
            if not (0 <= i < 10000 and 1.1 <= lo <= hi <= 3):
                raise ValueError("Invalid training row")
            if i >= n:
                continue
            if layout[i, j]:
                raise ValueError("Duplicate group")
            layout[i, j] = True
            keep[i] &= lo <= baseline[k] <= hi
            lower[i] = max(lower[i], lo)
            upper[i] = min(upper[i], hi)
    ids = np.flatnonzero(layout.any(1))
    ok = (lower[ids, None] <= GRID) & (GRID <= upper[ids, None])
    labels = np.column_stack((keep[ids], ok))
    return (
        torch.from_numpy(ids),
        torch.from_numpy(layout[ids]).float(),
        torch.from_numpy(labels).float(),
    )


def stamp(root):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "seed": SEED,
        "base": old.fit.stamp(root),
        "bank": digest(bank_path(root)),
        "helpers": [digest(Path(q.__file__)) for q in (old.axis, source.vote, old.fit)],
    }


def model(size):
    torch.manual_seed(SEED)
    return ActionNet(size)


def fit(x, groups, labels, path, arm):
    ids, layout, y = labels
    x = x[ids] if arm == "visual" else torch.zeros_like(x[ids])
    net = model(len(groups))
    start = source.reg.parameters(net)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    batches = torch.Generator().manual_seed(SEED)
    history = []
    for _ in range(20):
        total = 0.0
        for batch in torch.randperm(len(ids), generator=batches).split(128):
            logits = net(x[batch], layout[batch])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[batch])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        history.append(total / len(ids))
    f = path / (arm + ".pt")
    if not f.exists():
        tmp = f.with_suffix(".pending")
        try:
            with tmp.open("xb") as out:
                torch.save(net.state_dict(), out)
            tmp.replace(f)
        finally:
            tmp.unlink(missing_ok=True)
    check = model(len(groups))
    check.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    final = source.reg.parameters(net)
    if source.reg.parameters(check) != final:
        raise ValueError("Weight replay failed")
    return {"initial": start, "trained": final, "file": digest(f), "loss": history}


def run(root, first):
    source.reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = stamp(root)
    directory = root / STUDY
    directory.mkdir(exist_ok=True)
    record_json(directory / "protocol.json", cfg)
    src = root / source.STUDY / "all"
    groups = read(src / "votes.json")
    n = 128 if first else 10000
    if not first:
        pilot = read(directory / "first/done.json")
        if pilot["n"] != 128 or pilot["protocol"] != digest(
            directory / "protocol.json"
        ):
            raise ValueError("Wrong pilot")
    path = directory / ("first" if first else "all")
    path.mkdir(exist_ok=True)
    x = torch.from_numpy(np.load(src / "grid.npy", allow_pickle=False)[:n]).float()
    labels = targets(groups, n, medians(read(bank_path(root)), groups))
    if (
        x.shape != (n, 1440)
        or not torch.isfinite(x).all()
        or len(groups) != 1059
        or (not first and (len(labels[0]) != 6488 or labels[1].sum().item() != 43864))
    ):
        raise ValueError("Cohort drift")
    fits = {k: fit(x, groups, labels, path, k) for k in ARMS}
    if len({z["initial"] for z in fits.values()}) != 1:
        raise ValueError("Initialization drift")
    meta = {
        "protocol": digest(directory / "protocol.json"),
        "n": n,
        "active": len(torch.unique(labels[0])),
        "groups": len(groups),
        "rows": int(labels[1].sum()),
        "keep": int(labels[2][:, 0].sum()),
        "shared": int((labels[2][:, 1:].sum(1) > 0).sum()),
        "empty": int((labels[2].sum(1) == 0).sum()),
        "fits": fits,
    }
    record_json(path / "done.json", meta)
    if read(path / "done.json") != meta:
        raise ValueError("Changed training trace")
    print(
        n,
        meta["active"],
        meta["rows"],
        meta["empty"],
        [f["loss"][-1] for f in fits.values()],
        digest(path / "done.json"),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
