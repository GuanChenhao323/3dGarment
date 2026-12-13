"""Learn which gathers in one design can exchange inverse-ratio predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_gather_contrast import HIGH, LOW, WIDTH, training_samples
from train_gather_contrast import helpers as previous
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_remaining_counts import order_hash

MODES = ("single", "shuffled", "peers")
EPS = 1e-6
AUX = 0.05


def helpers():
    return {**previous(), **signature(("train_gather_peers",))}


def exchange(u, w, group, mode, permutation):
    if mode == "single":
        return u
    if mode == "shuffled":
        if not torch.equal(group, group[permutation]) or not torch.equal(
            permutation.sort().values, torch.arange(len(u))
        ):
            raise ValueError("Permuted outside design")
        w = w[permutation][:, permutation]
    elif mode != "peers":
        raise ValueError("Unknown pooling")
    return (w @ u) / w.sum(1)


class Peers(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(392, 64), nn.SiLU())
        self.value = nn.Linear(64, 1)
        self.key = nn.Linear(64, 16)
        self.bias = nn.Parameter(torch.tensor(2.5))

    def forward(self, x, group, mode, permutation):
        h = self.input(x)
        u = LOW + (HIGH - LOW) * self.value(h).squeeze(-1).sigmoid()
        k = self.key(h)
        # Only within-design off-diagonals train the metric or carry a message.
        within = group[:, None] == group[None, :]
        diag = torch.eye(len(u), dtype=torch.bool)
        active = within & ~diag
        i, j = torch.where(active)
        logits = self.bias - (k[i] - k[j]).square().sum(1)
        w = diag.to(u).index_put((i, j), logits.sigmoid())
        return exchange(u, w, group, mode, permutation), (i, j, logits)


def partition(counts, rng):
    sizes = np.asarray(counts, dtype=int)
    group = torch.from_numpy(np.repeat(np.arange(len(sizes)), sizes))
    p = np.arange(len(group))
    for start, n in zip(np.cumsum(sizes) - sizes, sizes, strict=True):
        if n > 1:
            p[start : start + n] = start + rng.permutation(n)
    return group, torch.from_numpy(p)


def fit(mode, prepared, offsets, orders, out):
    z, u, indexes, _ = prepared
    torch.manual_seed(SEED)
    model = Peers()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        rng = np.random.default_rng(SEED + epoch)
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Wrong schedule")
        n = pairs = equal = steps = 0
        total = np.zeros(2)
        for ids in chunks:
            ids_ = [indexes[i] for i in ids]
            a = torch.from_numpy(np.concatenate(ids_)).long()
            if not len(a):
                continue
            g, perm = partition([len(t) for t in ids_], rng)
            opt.zero_grad(set_to_none=True)
            pred, (i, j, logit) = model(z[a], g, mode, perm)
            y = u[a]
            same = (y[i] - y[j]).abs() <= EPS
            aux = (
                F.binary_cross_entropy_with_logits(logit, same.float())
                if len(i)
                else logit.sum() * 0
            )
            err = F.smooth_l1_loss(pred, y, beta=WIDTH)
            (err + AUX * aux).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += [float(err.detach()) * len(a), float(aux.detach()) * len(i)]
            n += len(a)
            pairs += len(i)
            equal += int(same.sum())
            steps += 1
        if n != len(u) or (n, pairs // 2, equal // 2) not in (
            (55096, 285237, 104575),
            (788, 4258, 1446),
        ):
            raise ValueError(f"Unexpected peer counts {n} {pairs} {equal}")
        history.append(
            {
                "epoch": epoch + 1,
                "steps": steps,
                "n": n,
                "pairs": pairs // 2,
                "equal": equal // 2,
                "loss": (total / [n, pairs]).tolist(),
            }
        )
        sched.step()
        print(
            mode,
            epoch + 1,
            n,
            pairs // 2,
            equal // 2,
            round(total[0] / n, 6),
            flush=True,
        )
    path = out / (mode + ".pt")
    torch.save(model.state_dict(), path)
    record_json(
        out / (mode + ".json"),
        {
            "weights": digest(path),
            "mode": mode,
            "history": history,
            "source": digest(out / "protocol.json"),
        },
    )


def train(features, data, serial, plain, relations, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 10000
        or len(cfg["orders"]) != 18
    ):
        raise ValueError("Wrong inputs")
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    prepared = training_samples(data, cache, offsets)
    del cache
    groups = prepared[-1]
    if not small and (
        len(prepared[0]),
        len(groups),
        sum(len(v) for v in groups if len(v) > 1),
    ) != (55096, 41606, 17865):
        raise ValueError("Wrong group support")
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "training": cfg,
            "small": small,
            "orders": orders,
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "width": WIDTH,
            "seed": SEED,
            "pairs_expected": 4258 if small else 285237,
            "weight": AUX,
            "eps": EPS,
        },
    )
    files = {}
    for mode in MODES:
        fit(mode, prepared, offsets, orders, out)
        files[mode] = digest(out / (mode + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )


def load(root, cfg, plain, relations, first):
    meta = read(root / "protocol.json")
    done = read(root / "done.json")
    if (
        meta["helpers"] != helpers()
        or meta["training"] != cfg
        or (meta["small"] and not first)
        or (not meta["small"] and meta["orders"] != cfg["orders"])
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or done["source"] != digest(root / "protocol.json")
        or set(done["files"]) != set(MODES)
    ):
        raise ValueError("Changed source")
    result = {}
    for m in MODES:
        file = root / (m + ".pt")
        mark = root / (m + ".json")
        proof = read(mark)
        if (
            proof["mode"] != m
            or proof["source"] != done["source"]
            or proof["weights"] != digest(file)
            or done["files"][m] != digest(mark)
            or len(proof["history"]) != len(meta["orders"])
        ):
            raise ValueError("Invalid weights")
        head = Peers()
        head.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
        result[m] = head.eval()
    return result, meta["small"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
