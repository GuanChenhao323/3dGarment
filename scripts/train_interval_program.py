"""Fit equality, directed allowance and gather as distributions over signed intervals."""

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
from train_remaining_counts import order_hash
from train_signed_feed import HIGH, LOW, SCALE, K
from train_signed_feed import helpers as feed_helpers

MODES = ("categorical", "interval", "measured")
E = 33


def helpers():
    return {
        **feed_helpers(),
        **signature(("train_signed_feed", "train_reachable_vertex")),
    }


class Program(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(392, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 3 + E + K),
        )

    def forward(self, x):
        h = self.layer(x)
        return (
            torch.cat((h[:, :, 0].mean(1, keepdim=True), h[:, :, 1], h[:, :, 2]), 1),
            h[:, :, 3 : 3 + E],
            h[:, :, 3 + E :],
        )


def encode(y, low, high, n):
    pos = ((1 - (-y[:, 1]).exp() - low) * (n - 1) / (high - low)).clamp(0, n - 1)
    left = pos.long().clamp_max(n - 2)
    dx = pos - left
    return y.new_zeros(len(y), n).scatter_(
        1, torch.stack((left, left + 1), 1), torch.stack((1 - dx, dx), 1)
    )


def endpoint_error(p, e, g, label, allowance, gather):
    # Each side gets a positive coordinate. Reflecting the other side exchanges endpoints.
    # Below LOW, gathering always moves both endpoints. Ease moves only the outer one.
    truth = F.one_hot(label, 5).to(p)
    delta = p[:, 3:] - truth[:, 3:]
    outer = (
        delta[:, :, None]
        + p[:, 1:3, None] * (1 - e[:, :, :-1].cumsum(2))
        - truth[:, 1:3, None] * (1 - allowance[:, None, :-1].cumsum(2))
    )
    near = 0.5 * LOW * (outer.square().mean(2) + delta.square())
    # Beyond LOW, all remaining probability mass is on gathers.
    far = p[:, 3:, None] * (1 - g[:, :, :-1].cumsum(2)) - truth[:, 3:, None] * (
        1 - gather[:, None, :-1].cumsum(2)
    )
    return (near + (HIGH - LOW) * far.square().mean(2)).sum(1)


def loss(out, y, joint):
    logits, ease, mag = out
    label = y[:, 0].long()
    e = encode(y, 0.0, LOW, E)
    g = encode(y, LOW, HIGH, K)
    idx = torch.arange(len(y)), (label - 1) % 2
    econ = F.cross_entropy(ease[idx], e, reduction="none") * (
        (label == 1) | (label == 2)
    )
    gcon = F.cross_entropy(mag[idx], g, reduction="none") * (label >= 3)
    score = endpoint_error(
        logits.softmax(1), ease.softmax(2), mag.softmax(2), label, e, g
    ).mean()
    return torch.stack(
        (
            F.cross_entropy(logits, label),
            (econ + gcon).mean(),
            score if joint else score.detach(),
        )
    )


def decode(out):
    logits, ease, mag = out
    if not all(torch.isfinite(t).all() for t in out):
        raise ValueError("Invalid distribution")
    p = logits.double().softmax(1)

    def median(t, lo, hi):
        a = t.double().softmax(2)
        i = (a.cumsum(2) < 0.5).sum(2).clamp_max(a.size(2) - 1)
        return (1 / (1 - lo - (hi - lo) * i.double() / (a.size(2) - 1))).tolist()

    e = median(ease, 0.0, LOW)
    g = median(mag, LOW, HIGH)
    codes = []
    for i, k in enumerate(p.argmax(1).tolist()):
        j = (k - 1) % 2
        if k == 0:
            codes.append(0)
        elif k <= 2:
            codes.append(["ease", j, min(0.1, max(0.0, e[i][j] - 1))])
        else:
            codes.append(["gather", j, min(3.0, max(1.1, g[i][j]))])
    return codes, p.tolist()


def fit(mode, data, offsets, orders, out):
    torch.manual_seed(SEED)
    head = Program()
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
            terms = loss(head(x), y, mode != "categorical")
            (
                terms[0] + terms[1] + (0 if mode == "categorical" else SCALE) * terms[2]
            ).backward()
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
            "bins": [E, K],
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
        or meta["bins"] != [E, K]
        or meta["scale"] != SCALE
        or meta["seed"] != SEED
        or meta["orders"] != cfg["orders"]
    ):
        raise ValueError("Stale model")
    models = {}
    for m in MODES:
        f = folder / (m + ".pt")
        row = done["models"][m]
        if digest(f) != row["weights"] or len(row["history"]) != 18:
            raise ValueError("Changed weights")
        head = Program()
        head.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        models[m] = head.eval()
    return models


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
