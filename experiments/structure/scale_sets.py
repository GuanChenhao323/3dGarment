"""Categorical supervision over the sets of acceptable five-bit scale indices."""

import numpy as np
import torch
from fit_bundle_axis import load_fit
from predict_scale_reader import menu
from predict_stitch_program import digest, read
from torch import nn

from experiments.structure import command_state as law

SOURCE = "1fc55a4a96309e485788241361317dc9fefef1b7936d18cac3d085e31b97bb95"
K = law.K


def catalog(root, data, cfg, m):
    folder = root / "interval_metric"
    p = folder / "protocol.json"
    r = read(p)
    t = read(root / "typed_fit/all/done.json")
    if (
        digest(p) != SOURCE
        or digest(folder / "records.npy") != r["records"]
        or r["paired"] != cfg["paired"]
        or r["axis"] != digest(root / "axis_fit/full.json")
        or any(m[k] != t[k] for k in ("keys", "vocab", "bank"))
    ):
        raise ValueError("Incompatible interval archive")
    weights = load_fit(root, data, cfg)
    grids = {}
    for h, group in enumerate(m["bank"]):
        for j, (types, med, _) in enumerate(group):
            if not any(types):
                continue
            a, c = weights[f"{h}_{j}"][-5:-3]
            changing = np.flatnonzero(a < c)
            if not len(changing):
                continue
            (triple,) = {(a[i], med[i], c[i]) for i in changing}
            grids[h, j] = (set(changing.tolist()), menu(triple))
    if len(grids) != 1361:
        raise ValueError("Grid support drift")
    return grids


def train_arrays(root, grids, selections):
    n = len(selections)
    rows = [[] for _ in range(n)]
    bitsets = set()
    keys = {key: i for i, key in enumerate(grids)}
    freq = np.zeros((len(keys), 32), dtype=int)
    missing = 0
    table = np.load(root / "interval_metric/records.npy", allow_pickle=False)
    seen = [set() for _ in range(n)]
    for h, i, j, center, lo, hi in table[table[:, 1] < n]:
        i, key = int(i), (int(h), int(j))
        if key not in selections[i] or key in seen[i] or not lo <= center <= hi:
            raise ValueError("Address or interval mismatch")
        seen[i].add(key)
        if key not in grids:
            continue
        g = np.exp(grids[key][1])
        accept = (lo <= g) & (g <= hi)
        freq[keys[key]] += accept
        bits = sum(1 << int(k) for k in np.flatnonzero(accept))
        rows[i].append((keys[key], bits))
        bitsets.add(bits)
        missing += int(not bits)
    if seen != selections:
        raise ValueError("Missing bundles")
    classes = sorted(bitsets)
    index = {k: i for i, k in enumerate(classes)}
    counts = [len(v) for v in rows]
    ids = torch.full((n, max(counts)), -1, dtype=torch.long)
    labels = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        for j, (d, b) in enumerate(row):
            ids[i, j] = d
            labels[i, j] = index[b]
    summary = {
        "observations": sum(counts),
        "designs": sum(bool(c) for c in counts),
        "none": missing,
        "median_misses": int(sum(counts) - freq[:, 0].sum()),
    }
    if n == 10000 and list(summary.values()) != [55396, 7573, 3389, 42552]:
        raise ValueError("Wrong support")
    return ids, labels, classes, freq.argmax(1).tolist(), summary


class Sets(nn.Module):
    def __init__(self, visual, layout, groups, classes):
        super().__init__()

        def branch(n):
            return nn.Sequential(nn.Linear(n, 128), nn.LayerNorm(128), nn.GELU())

        self.image = branch(visual)
        self.layout = branch(layout)
        self.project = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 96))
        self.identity = nn.Embedding(groups, 96)
        self.gate = nn.Linear(96, K)
        self.scores = nn.Sequential(nn.SiLU(), nn.Linear(96, K * classes))
        self.classes = classes

    def forward(self, x, z, ids):
        hidden = self.project(torch.cat((self.image(x), self.layout(z)), dim=1))
        w = self.gate(hidden).log_softmax(1)
        i, j = torch.where(ids >= 0)
        scores = self.scores(hidden[i] + self.identity(ids[i, j])).reshape(
            len(i), K, self.classes
        )
        return w, scores.log_softmax(2), i, j


def loss(out, labels, independent):
    w, p, i, j = out
    hit = p.gather(2, labels[i, j, None, None].expand(-1, K, 1)).squeeze(2)
    if independent:
        return -torch.logsumexp(w[i] + hit, dim=1).sum() / len(w)
    total = torch.zeros_like(w).index_add_(0, i, hit)
    return -torch.logsumexp(w + total, dim=1).mean()


def accept_matrix(classes):
    return np.array(
        [[(int(v) >> j) & 1 for j in range(32)] for v in classes], dtype=float
    )


def choose(w, scores, independent=False):
    """Remove dominated indices and maximize whole-program pass probability."""
    if not scores:
        return (), 0
    if any(
        np.any(s < 0) or np.any(s > 1 + 1e-8) or not np.isfinite(s).all()
        for s in scores
    ):
        raise ValueError("Invalid coverage probability")
    if any((s.max(axis=1) == 0).all() for s in scores):
        return (0,) * len(scores), 0
    if independent:
        return tuple(int(np.argmax(np.exp(w) @ s)) for s in scores), 0
    opts = []
    menus = []
    for s in scores:
        live = np.flatnonzero(s.max(0) > 0)
        x = s[:, live].T
        ge = (x[:, None] >= x[None, :]).all(2)
        gt = (x[:, None] > x[None, :]).any(2)
        drop = (ge & (gt | (live[:, None] < live[None, :]))).any(0)
        keep = live[~drop]
        if not (s[:, keep] > 0).all():
            raise ValueError("Softmax underflow")
        opts.append(keep)
        menus.append(np.log(s[:, keep]))
    result, nodes = law.best(w, menus)
    return tuple(int(o[j]) for o, j in zip(opts, result, strict=True)), nodes
