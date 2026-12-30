"""Estimate simultaneous gather tolerance from the shared image and directed group."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from torch import nn

from experiments.structure import fit_local_gather as source

STUDY = "shared_interval_fit"
SPEC = Path("docs/shared-gather-intervals.md")
TRAIN = "d24fc38fa24ca32de76cef7552d30f9e233f9519d42578dfcdf31bdea94751ef"
GRID = np.arange(110, 301) / 100
SEED = 330
ARMS = ("visual", "zero")


class IntervalNet(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(1440, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.2)
        )
        self.group = nn.Embedding(groups, 96)
        self.read = nn.Sequential(
            nn.Linear(288, 128), nn.GELU(), nn.Linear(128, len(GRID))
        )

    def forward(self, images, ids, groups):
        h = self.encode(images)[ids]
        g = self.group(groups)
        return self.read(torch.cat((h, g, h * g), dim=1))


def targets(groups, n):
    rows = []
    for j, k in enumerate(sorted(groups)):
        block = groups[k]
        for i, (lo, hi) in zip(block["ids"], block["intervals"], strict=True):
            if not (0 <= i < 10000 and 1.1 <= lo <= hi <= 3):
                raise ValueError("Invalid training intersection")
            if i < n:
                rows.append((i, j, lo, hi))
    rows.sort()
    if len({(i, j) for i, j, _, _ in rows}) != len(rows):
        raise ValueError("Repeated directed group")
    i, j, lo, hi = np.asarray(rows).T
    mask = (lo[:, None] <= GRID) & (GRID <= hi[:, None])
    ids = torch.tensor(i, dtype=torch.long)
    weights = torch.bincount(ids, minlength=n)[ids].float().reciprocal()
    return (
        ids,
        torch.tensor(j, dtype=torch.long),
        torch.from_numpy(mask).float(),
        weights,
    )


def stamp(root):
    d = root / source.STUDY
    if digest(d / "all/done.json") != TRAIN:
        raise ValueError("Training source drift")
    source.check(d, "all")
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": TRAIN,
        "seed": SEED,
        "helper": digest(Path(source.__file__)),
    }


def model(size):
    torch.manual_seed(SEED)
    return IntervalNet(size)


def fit(x, groups, labels, path, arm):
    if arm == "zero":
        x = torch.zeros_like(x)
    ids, j, y, weights = labels
    net = model(len(groups))
    start = source.reg.parameters(net)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    batches = torch.Generator().manual_seed(SEED)
    active = torch.unique(ids)
    chunks = [
        t
        for t in torch.split(
            torch.arange(len(ids)), torch.bincount(ids, minlength=len(x)).tolist()
        )
    ]
    history = []
    for _ in range(20):
        loss_sum = 0.0
        for batch in active[torch.randperm(len(active), generator=batches)].split(128):
            counts = [chunks[b] for b in batch.tolist()]
            loc = torch.cat(counts)
            at = torch.repeat_interleave(
                torch.arange(len(batch)), torch.tensor(list(map(len, counts)))
            )
            if not torch.equal(batch[at], ids[loc]):
                raise ValueError("Wrong image")
            logits = net(x[batch], at, j[loc])
            losses = nn.functional.binary_cross_entropy_with_logits(
                logits, y[loc], reduction="none"
            ).mean(1)
            loss = (losses * weights[loc]).sum() / len(batch)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(batch)
        history.append(loss_sum / len(active))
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
    labels = targets(groups, n)
    if (
        x.shape != (n, 1440)
        or not torch.isfinite(x).all()
        or len(groups) != 1059
        or (not first and len(labels[0]) != 43864)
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
        "rows": len(labels[0]),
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
