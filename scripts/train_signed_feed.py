"""Learn the sign and extent of fabric removal with an explicit no-gather atom."""

import argparse
import math
from pathlib import Path

import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_inverse_gather import directions
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_receiver import sources
from train_remaining_counts import order_hash

MODES = ("separate", "coupled", "measured")
K = 129
LOW = 1 - 1 / 1.1
HIGH = 1 - 1 / 3
SCALE = 5.0


def helpers():
    return {
        **sources(),
        **signature(
            (
                "train_inverse_gather",
                "train_receiver",
                "train_anonymous",
                "train_remaining_counts",
                "predict_pair_readout",
            )
        ),
    }


class Feed(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(392, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, K + 2),
        )

    def forward(self, x):
        h = self.layer(x)
        return torch.cat((h[:, :, 0].mean(1, keepdim=True), h[:, :, 1]), 1), h[:, :, 2:]


def distribution(role, amount):
    # Increasing signed removed fraction. Left donor has negative sign.
    sides = role[:, 1:, None] * amount
    return torch.cat((sides[:, 0].flip(1), role[:, :1], sides[:, 1]), 1)


def encode_label(y):
    role = (y[:, 0].long() - 2).clamp_min(0)
    pos = ((1 - (-y[:, 1]).exp() - LOW) / (HIGH - LOW) * (K - 1)).clamp(0, K - 1)
    left = pos.long().clamp_max(K - 2)
    frac = pos - left
    mass = y.new_zeros(len(y), K)
    mass.scatter_(1, torch.stack((left, left + 1), 1), torch.stack((1 - frac, frac), 1))
    return role, mass


def ordered(role, amount, truth, law, joint):
    one = F.one_hot(truth, 3).to(role)
    if joint:
        delta = distribution(role, amount) - distribution(
            one, law[:, None].expand(-1, 2, -1)
        )
        gaps = role.new_full((2 * K,), (HIGH - LOW) / (K - 1))
        gaps[K - 1 : K + 1] = LOW
        return ((delta[:, :-1].cumsum(1) ** 2) * gaps).sum(1)
    # Control: the central intervals judge only role. Tails are scored
    # independently conditional on the supervised donor.
    center = LOW * (role[:, 1:] - one[:, 1:]).square().sum(1)
    selected = (amount * one[:, 1:, None]).sum(1)
    outer = (selected - law)[:, :-1].cumsum(1).square().mean(1) * (HIGH - LOW)
    return center + (truth > 0) * outer


def loss(out, y, joint):
    logits, bins = out
    t, law = encode_label(y)
    cls = F.cross_entropy(logits, t, reduction="none")
    ix = (t - 1).clamp_min(0)
    mag = F.cross_entropy(bins[torch.arange(len(t)), ix], law, reduction="none") * (
        t > 0
    )
    score = ordered(logits.softmax(1), bins.softmax(2), t, law, joint)
    return torch.stack((cls.mean(), mag.mean(), score.mean()))


def decode(out):
    logits, bins = out
    p = logits.double().softmax(1)
    a = bins.double().softmax(2)
    if not torch.isfinite(p).all() or not torch.isfinite(a).all():
        raise ValueError("Nonfinite prediction")
    indices = (a.cumsum(2) < 0.5).sum(2).clamp_max(K - 1)
    result = []
    for c, values in zip(p.argmax(1).tolist(), indices.tolist(), strict=True):
        if not c:
            result.append(0)
        else:
            r = 1 / (1 - LOW - values[c - 1] * (HIGH - LOW) / (K - 1))
            result.append(["gather", c - 1, min(3.0, max(1.1, r))])
    return result, p.tolist(), indices.tolist()


def fit(mode, data, offsets, orders, out):
    torch.manual_seed(SEED)
    head = Feed()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, expected in enumerate(orders):
        parts = batches(offsets, epoch)
        if order_hash(parts) != expected:
            raise ValueError("Changed order")
        tally = torch.zeros(3)
        count = gathers = clipped = 0
        for ids in parts:
            x, y = [torch.cat([data[i][j] for i in ids]) for j in (0, 1)]
            y = y[:, int(mode != "measured")]
            opt.zero_grad(set_to_none=True)
            terms = loss(head(x), y, mode != "separate")
            (terms[0] + terms[1] + SCALE * terms[2]).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tally += len(y) * terms.detach()
            count += len(y)
            gathers += int((y[:, 0] >= 3).sum())
            clipped += int(((y[:, 0] >= 3) & (y[:, 1] > math.log(3) + 1e-6)).sum())
        sched.step()
        if count != (3971 if len(data) == 128 else 301662):
            raise ValueError("Dropped seams")
        if len(data) == 10000 and gathers != (56552 if mode == "measured" else 55096):
            raise ValueError("Unexpected source")
        history.append(
            {
                "epoch": epoch + 1,
                "seams": count,
                "gathers": gathers,
                "clipped": clipped,
                "loss": (tally / count).tolist(),
                "steps": len(parts),
            }
        )
        print(mode, epoch + 1, count, gathers, clipped, flush=True)
    f = out / (mode + ".pt")
    with f.open("xb") as stream:
        torch.save(head.state_dict(), stream)
    return {"weights": digest(f), "history": history}


def run(features, data, serial, plain, relations, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if not out.resolve().is_relative_to(Path.home().resolve()) or len(x) != 10000:
        raise ValueError("Wrong inputs")
    offsets, rows = prepare(net, x, heads(relations, plain, cfg), data, small)
    records = [(directions(a, idx), labels) for a, _, idx, _, _, labels in rows]
    del rows
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if small else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "small": small,
            "seed": SEED,
            "orders": orders,
            "paired": cfg["paired"],
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "bins": K,
            "scale": SCALE,
        },
    )
    models = {m: fit(m, records, offsets, orders, out) for m in MODES}
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "models": models}
    )
    print("complete", len(records), flush=True)


def load(folder, cfg, plain, relations):
    meta = read(folder / "protocol.json")
    done = read(folder / "done.json")
    if (
        meta["code"] != digest(Path(__file__))
        or meta["helpers"] != helpers()
        or done["source"] != digest(folder / "protocol.json")
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or meta["paired"] != cfg["paired"]
        or meta["small"]
        or meta["orders"] != cfg["orders"]
    ):
        raise ValueError("Stale model")
    models = {}
    for m in MODES:
        f = folder / (m + ".pt")
        row = done["models"][m]
        if digest(f) != row["weights"] or len(row["history"]) != 18:
            raise ValueError("Changed weights")
        head = Feed()
        head.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        models[m] = head.eval()
    return models


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
