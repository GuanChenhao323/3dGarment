"""Learn a similarity per local structural option from directed interval compatibility."""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_ordered_amounts import inventory
from bundle_neighbors import collect
from fit_bundle_axis import load_fit
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_frozen_vision import checksum
from seam_fragments import signature
from select_graph_ridge import persist
from torch import nn
from torch.nn.functional import normalize
from train_pair_readout import backbone
from train_regional_programs import parameters

SEED = 1212
ARMS = ("joint", "role")
SPEC = Path("docs/interval-neighborhood.md")


def bounds(values):
    changing = {(lo, hi) for _, _, lo, hi in values if lo < hi}
    if len(changing) > 1:
        raise ValueError("Unshared range")
    return next(iter(changing), (1.0, 1.0))


def occurrence(values, logs, lengths):
    a, b = bounds(values)
    centers = set()
    left, right = a, b
    for (_, _, lo, hi), r, length in zip(values, logs, lengths, strict=True):
        c = float(np.exp(r))
        if not lo - 1e-9 <= c <= hi + 1e-9:
            raise ValueError("Outside training range")
        if lo == hi:
            continue
        centers.add(c)
        if not length > 0 or not np.isfinite(length):
            raise ValueError("Invalid receiver")
        radius = 3 * c / length
        left = max(left, c - radius)
        right = min(right, c + radius)
    if len(centers) > 1 or left > right:
        raise ValueError("Incompatible targets")
    center = float(np.clip(next(iter(centers), 1.0), a, b))
    if not left <= center <= right:
        raise ValueError("Lost observation")
    return center, left, right


def training_table(data, paired, cfg, root, m):
    _, groups = collect(data, paired, cfg, m)
    bank = inventory(m, load_fit(root, data, cfg))
    table = []
    for h, (ids, rows) in sorted(groups.items()):
        labels = {tuple(t): j for j, (t, _, _) in enumerate(m["bank"][h])}
        for i, (types, logs, lengths) in zip(ids, rows, strict=True):
            j = labels[tuple(types)]
            table.append((h, i, j, *occurrence(bank[h, j], logs, lengths)))
    t = np.asarray(table, dtype=float)
    if t.shape != (181942, 6) or not np.isfinite(t).all():
        raise ValueError("Invalid observation count")
    return t


def slices(t):
    for group in np.split(t, np.flatnonzero(np.diff(t[:, 0])) + 1):
        if len(group):
            yield int(group[0, 0]), group


class Metric(nn.Module):
    def __init__(self, width, n):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(width, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 48)
        )
        self.gates = nn.Parameter(torch.zeros(n, 48))

    def forward(self, x, indices):
        return normalize(self.encoder(x) * self.gates[indices].exp(), dim=-1)


def pairs(obs, valid, kind):
    label, center, lo, hi = obs.unbind(-1)
    available = (
        valid[:, :, None]
        & valid[:, None, :]
        & ~torch.eye(valid.shape[-1], dtype=torch.bool)
    )
    same = available & (label[:, :, None] == label[:, None, :])
    if kind == "joint":
        same = (
            same
            & (lo[:, :, None] <= center[:, None, :])
            & (center[:, None, :] <= hi[:, :, None])
        )
    elif kind != "role":
        raise ValueError("Unknown objective")
    return available, same


def step(net, x, t, ids, arm):
    valid = ids >= 0
    u = t[ids.clamp_min(0)]
    available, target = pairs(u[:, :, 2:], valid, arm)
    rows = target.any(-1)
    if not rows.any():
        return None, 0
    z = net(x[u[:, :, 1].long()], u[:, :, 0].long())
    logits = (z @ z.transpose(1, 2)) * 10
    logits = logits.masked_fill(~available, -1e5)
    p = logits.log_softmax(-1)
    loss = -(target * p).sum(-1) / target.sum(-1).clamp_min(1)
    return loss[rows].mean(), int(rows.sum())


def batches(t, seed):
    rng = np.random.default_rng(seed)
    groups = []
    start = 0
    for _, v in slices(t):
        n = len(v)
        if n >= 3 and (np.ptp(v[:, 2]) > 0 or np.ptp(v[:, 3]) > 0):
            order = start + rng.permutation(n)
            groups.extend(np.array_split(order, (n + 63) // 64))
        start += n
    rng.shuffle(groups)
    for pos in range(0, len(groups), 16):
        chunk = groups[pos : pos + 16]
        ids = np.full((len(chunk), max(map(len, chunk))), -1, dtype=int)
        for j, idx in enumerate(chunk):
            ids[j, : len(idx)] = idx
        yield torch.from_numpy(ids)


def train(x, t, n, epochs, folder, arm):
    torch.manual_seed(SEED)
    net = Metric(x.size(1), n)
    init = parameters(net)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    obs = torch.from_numpy(t)
    history = []
    for epoch in range(epochs):
        total = 0.0
        used = 0
        for ids in batches(t, SEED + epoch):
            opt.zero_grad(set_to_none=True)
            loss, count = step(net, x, obs, ids, arm)
            if not count:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * count
            used += count
        if not used:
            raise ValueError("Empty epoch")
        sched.step()
        history.append([used, total / used])
        print(arm, epoch + 1, used, total / used, flush=True)
    path = folder / (arm + ".pt")
    with path.open("xb") as f:
        torch.save(net.state_dict(), f)
    return {"initial": init, "weights": digest(path), "history": history}


def protocol(root, data, cfg):
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "audit_ordered_amounts",
                "bundle_neighbors",
                "train_amount_selector",
                "fit_bundle_axis",
                "train_typed_links",
                "train_pair_readout",
                "train_regional_programs",
                "select_graph_ridge",
                "boundary_bundles",
                "project_frozen_vision",
            )
        ),
        "plan": digest(SPEC),
        "paired": cfg["paired"],
        "data": digest(data / "protocol.json"),
        "bank": digest(root / "typed_fit/all/done.json"),
        "images": cfg["images"],
        "axis": digest(root / "axis_fit/full.json"),
    }


def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if digest(paired / "paired.json") != cfg["paired"] or len(x) != 10000:
        raise ValueError("Different training data")
    out = root / "interval_metric"
    out.mkdir(exist_ok=True)
    m = read(root / "typed_fit/all/done.json")
    meta = protocol(root, data, cfg)
    p = out / "records.npy"
    if first:
        persist(p, training_table(data, paired, cfg, root, m))
    meta["records"] = digest(p)
    record_json(out / "protocol.json", meta)
    source = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != source:
        raise ValueError("Different pilot")
    t = np.load(p, allow_pickle=False)
    n, epochs = (128, 2) if first else (10000, 18)
    t = t[t[:, 1] < n]
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    fits = {}
    for arm in ARMS:
        status = folder / (arm + ".json")
        if not status.exists():
            result = train(x[:n], t, len(m["bank"]), epochs, folder, arm)
            record_json(status, dict(source=source, **result))
        v = read(status)
        if (
            v["source"] != source
            or digest(folder / (arm + ".pt")) != v["weights"]
            or len(v["history"]) != epochs
        ):
            raise ValueError("Incomplete model")
        fits[arm] = v
    if len({v["initial"] for v in fits.values()}) != 1:
        raise ValueError("Changed initialization")
    record_json(
        folder / "done.json",
        {
            "source": source,
            "n": n,
            "observations": len(t),
            "target": checksum(t),
            "fits": fits,
        },
    )
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
