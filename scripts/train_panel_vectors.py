"""Predict directed panel edge vectors, close their sum, then integrate to vertices."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import END, FREE, NEXT
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_closed_lengths import MODES, cache_rows, measure, project
from train_closed_lengths import helpers as previous
from train_pair_readout import backbone
from train_reachable_vertex import lengths
from train_receiver import pack
from train_remaining_counts import order_hash
from train_stitch_vertex import Vertex


def helpers():
    return {**previous(), **signature(("train_closed_lengths", "train_stitch_vertex"))}


def sizes(tokens):
    t = np.asarray(tokens)
    sep = np.flatnonzero((t == END) | (t == NEXT))
    counts = np.diff(np.r_[-1, sep]) - 1
    if (
        not len(counts)
        or sep[-1] != len(t) - 1
        or counts.min() < 3
        or counts.sum() != (t >= FREE).sum()
    ):
        raise ValueError("Bad contour")
    return counts.tolist()


def topology(counts, idx, n):
    c = torch.as_tensor(counts, dtype=torch.long)
    if c.min() < 3 or c.sum() != n:
        raise ValueError("Vertex count")
    panels = torch.arange(len(c)).repeat_interleave(c)
    end = c.cumsum(0) - 1
    nxt = torch.arange(n) + 1
    nxt[end] -= c
    if not torch.equal(nxt[idx[:, 0]], idx[:, 1]):
        raise ValueError("Inconsistent endpoints")
    sewn = torch.zeros(n, dtype=torch.bool)
    sewn[idx[:, 0]] = True
    if int(sewn.sum()) != len(idx):
        raise ValueError("Reused edge")
    return panels, nxt, sewn, c


def sums(x, panel, n):
    return x.new_zeros((n, *x.shape[1:])).index_add(0, panel, x)


def balance(d, top):
    """Minimize sum of correction costs subject to one zero vector sum per panel."""
    panel, _, sewn, count = top
    span = d.norm(dim=1).clamp_min(0.1)
    unit = d / span[:, None]
    # This 2x2 compliance prefers rotations to axial length changes on sewn edges.
    outer = unit[:, :, None] * unit[:, None, :]
    mat = (torch.eye(2, dtype=d.dtype) - 0.95 * sewn[:, None, None] * outer) * span[
        :, None, None
    ]
    blocks = sums(mat, panel, len(count))
    rhs = sums(d, panel, len(count))
    step = torch.linalg.solve(blocks, rhs.unsqueeze(-1)).squeeze(-1)
    return d - (mat @ step[panel, :, None]).squeeze(-1)


def integrate(d, base, top):
    panel, _, _, count = top
    # Accumulate in double precision so that leading panels cannot perturb later ones.
    pos = torch.cumsum(d.double(), 0) - d.double()
    start = count.cumsum(0) - count
    pos = (pos - pos[start][panel]).to(d.dtype)
    return pos + (sums(base - pos, panel, len(count)) / count[:, None])[panel]


def construct(d, base, idx, k, c, goal, top):
    ids = idx[:, 0]
    for _ in range(2):
        arc = lengths(d[ids], k, c)
        scale = goal.flatten() / arc.clamp_min(0.1)
        d = balance(d.index_copy(0, ids, d[ids] * scale[:, None]), top)
    return integrate(d, base, top)


class Vectors(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = Vertex().net

    def forward(self, x, idx, k, c, ratio, linked, top):
        base = x[:, 96:98].sinh() * 120
        d = base[top[1]] - base + 120 * self.head(x)
        size = lengths(d[idx[:, 0]], k, c).reshape(-1, 2)
        goal = project(size, ratio) if linked else size
        xy = construct(d, base, idx, k, c, goal, top)
        return xy, base, goal, d, measure(xy, idx, k, c), size


def objective(output, y, target, nxt):
    xy, _, _, d, after, size = output

    def smooth(a, b):
        return F.smooth_l1_loss(a, b, beta=0.1)

    truth = y.sinh()
    return torch.stack(
        [
            smooth((xy / 120).asinh(), y),
            smooth(size / 120, target / 120),
            smooth(after / 120, target / 120),
            smooth(d / 120, truth[nxt] - truth),
        ]
    )


def run(features, data, serial, plain, relations, fit, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    offsets, rows = cache_rows(net, x, cfg, data, plain, relations, fit, small)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    counts = [sizes(seq[i:j]) for i, j in pairwise(offsets)]
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if small else cfg["orders"]
    )
    if len(rows) != (128 if small else 10000) or len(cfg["orders"]) != 18:
        raise ValueError("Split")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "paired": cfg["paired"],
            "fits": [digest(d / "done.json") for d in (plain, relations, fit)],
            "seed": SEED,
            "orders": orders,
            "small": small,
            "iterations": 2,
            "axial_cost": 20,
            "loss": [1, 0.25, 0.25, 0.25],
        },
    )
    source = digest(out / "protocol.json")
    models = {}
    for m in MODES:
        torch.manual_seed(SEED)
        model = Vectors()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        models[m] = model, opt, sched
    history = []
    for epoch, stamp in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != stamp:
            raise ValueError("Order")
        total = {m: torch.zeros(4) for m in MODES}
        n = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            top = topology([n for i in ids for n in counts[i]], idx, len(a))
            n += len(target)
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(a, idx, k, c, r, m == "linked", top)
                loss = objective(output, y, target, top[1])
                (loss[0] + 0.25 * loss[1:].sum()).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m] += loss.detach()
        if n != (3971 if small else 301662):
            raise ValueError("Lost stitches")
        for _, _, sched in models.values():
            sched.step()
        history.append(
            {
                "steps": len(chunks),
                "seams": n,
                "loss": {m: (v / len(chunks)).tolist() for m, v in total.items()},
            }
        )
        print(
            epoch + 1,
            n,
            {m: [round(t, 6) for t in v] for m, v in history[-1]["loss"].items()},
            flush=True,
        )
    weights = {}
    for m, (model, _, _) in models.items():
        file = out / (m + ".pt")
        if file.exists():
            old = torch.load(file, map_location="cpu", weights_only=True)
            if any(not torch.equal(old[k], v) for k, v in model.state_dict().items()):
                raise ValueError("Different training run")
        else:
            torch.save(model.state_dict(), file)
        weights[m] = digest(file)
    record_json(
        out / "done.json", {"source": source, "weights": weights, "history": history}
    )


def load(root, cfg, plain, relations, fit):
    meta = read(root / "protocol.json")
    done = read(root / "done.json")
    if (
        meta["code"] != digest(Path(__file__))
        or meta["helpers"] != helpers()
        or meta["paired"] != cfg["paired"]
        or meta["fits"] != [digest(d / "done.json") for d in (plain, relations, fit)]
        or done["source"] != digest(root / "protocol.json")
        or len(meta["orders"]) != len(done["history"])
        or (not meta["small"] and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Stale fit")
    layers = {}
    for m in MODES:
        file = root / (m + ".pt")
        if digest(file) != done["weights"][m]:
            raise ValueError("Stale weights")
        layer = Vectors()
        layer.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        layers[m] = layer.eval()
    return layers, meta["small"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
