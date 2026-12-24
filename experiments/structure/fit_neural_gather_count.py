"""Learn additive scores over sorted neural gather margins, using training data only."""

import argparse
import math
from pathlib import Path

import torch
import train_signed_feed as feed
from torch import nn
from torch.nn import functional as F

from experiments.structure import predict_neural_gather_count as src

old = src.old
model = src.model
STUDY = "fit_neural_gather_count"
SPEC = Path("docs/learn-gather-count.md")
ARMS = ("context", "shift", "aligned")


def grid(p):
    src.distribution(p)
    margins = sorted([math.log(max(a, b) / f) for f, a, b in p], reverse=True)
    m = sum(d > 0 for d in margins)
    n = len(p)
    e = math.fsum(a + b for f, a, b in p)
    sd = math.sqrt(math.fsum(f * (a + b) for f, a, b in p))
    padded = [20.0, 20.0] + [min(20.0, max(-20.0, u)) for u in margins] + [-20.0, -20.0]
    rows = []
    base = [0.0]
    for d in margins:
        base.append(base[-1] + d)
    for k in range(n + 1):
        rows.append(
            [
                *(v / 5 for v in padded[k : k + 4]),
                float(k == 0),
                float(k == n),
                math.asinh(k / 10),
                math.asinh(n / 50),
                math.asinh(m / 10),
                math.asinh((k - m) / 10),
                math.asinh(e / 10),
                math.asinh(sd / 3),
                math.sin(math.pi * k / 2),
                math.cos(math.pi * k / 2),
            ]
        )
    score = torch.tensor([v - base[m] for v in base], dtype=torch.float64)
    if score.argmax().item() != m:
        raise ValueError("Base count mismatch")
    return torch.tensor(rows, dtype=torch.float64), score


def features(name, x):
    if name == "context":
        return torch.zeros_like(x)
    if name == "shift":
        return x.roll(1, 0)
    if name != "aligned":
        raise ValueError("Unknown source")
    return x


class Count(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(14, 32), nn.SiLU())
        self.visual = nn.Sequential(nn.Linear(1440, 16), nn.SiLU())
        self.final = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)

    def forward(self, v, raw, x):
        context = self.visual(x)[:, None, :].expand(-1, v.shape[1], -1)
        return raw + self.final(torch.cat((self.local(v), context), 2)).squeeze(2)


def pack(records):
    v, raw = zip(*records, strict=True)
    pad = nn.utils.rnn.pad_sequence
    return pad(v, batch_first=True), pad(
        raw, batch_first=True, padding_value=-torch.inf
    )


@torch.no_grad()
def build(net, x, cfg, data, relations, plain, trained, small):
    reader = feed.load(trained, cfg, plain, relations)["separate"]
    _, rows = feed.prepare(net, x, feed.heads(relations, plain, cfg), data, small)
    if len(rows) != (128 if small else 10000):
        raise ValueError("Training size")
    records = []
    target = []
    for a, _, idx, _, _, labels in rows:
        q = reader(feed.directions(a, idx))[0].double().softmax(1)
        y = labels[:, 1, 0]
        if len(q) != len(y):
            raise ValueError("Missing seam")
        records.append(grid(q.tolist()))
        target.append(int((y >= 3).sum()))
        if len(records) % 2000 == 0:
            print("training records", len(records), flush=True)
    if sum(target) != (788 if small else 55096):
        raise ValueError("Training labels")
    return (*pack(records), torch.tensor(target))


def fit(name, v, raw, y, x, epochs):
    torch.manual_seed(1212)
    head = Count().double()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    gen = torch.Generator().manual_seed(1212)
    image = features(name, x)
    history = []
    for epoch in range(epochs):
        loss = 0.0
        for ids in torch.randperm(len(v), generator=gen).split(64):
            opt.zero_grad(set_to_none=True)
            end = int(torch.isfinite(raw[ids]).sum(1).max())
            scores = head(v[ids, :end], raw[ids, :end], image[ids])
            obj = F.cross_entropy(scores, y[ids])
            obj.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss += float(obj.detach()) * len(ids)
        schedule.step()
        history.append(loss / len(v))
        if (epoch + 1) % 6 == 0 or epochs == 2:
            print(name, epoch + 1, history[-1], flush=True)
    return head.state_dict(), history


def run(features_path, data, serial, plain, relations, trained, root, small):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = feed.backbone(features_path, data, serial, plain, "train")
    out = root / STUDY / ("small" if small else "full")
    tag = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "small": small,
        "paired": cfg["paired"],
        "weights": [old.digest(p / "done.json") for p in (plain, relations, trained)],
        "modules": [old.digest(Path(m.__file__)) for m in (feed, src, old)],
        "helpers": feed.helpers(),
        "data": old.digest(data / "protocol.json"),
    }
    if not small:
        pilot = out.parent / "small"
        prev = old.read(pilot / "protocol.json")
        if prev != {**tag, "small": True} or old.read(pilot / "replay.json") != {
            "verified": old.digest(pilot / "done.json")
        }:
            raise ValueError("Pilot drift")
        tag["pilot"] = old.digest(pilot / "done.json")
    out.mkdir(parents=True, exist_ok=True)
    old.record_json(out / "protocol.json", tag)
    v, raw, y = build(net, x, cfg, data, relations, plain, trained, small)
    if x.shape != (10000, 1440):
        raise ValueError("Visual shape")
    replay = (out / "done.json").exists()
    weights = {}
    history = {}
    for key in ARMS:
        values, history[key] = fit(
            key, v, raw, y, x[: len(y)].double(), 2 if small else 18
        )
        path = out / (key + ".pt")
        if path.exists():
            stored = torch.load(path, map_location="cpu", weights_only=True)
            if set(values) != set(stored) or not all(
                torch.equal(w, stored[k]) for k, w in values.items()
            ):
                raise ValueError("Fit replay failed")
        elif replay:
            raise ValueError("Missing weights")
        else:
            torch.save(values, path)
        weights[key] = old.digest(path)
    old.record_json(
        out / "done.json",
        {
            "source": old.digest(out / "protocol.json"),
            "weights": weights,
            "history": history,
        },
    )
    receipt = old.digest(out / "done.json")
    if small and replay:
        old.record_json(out / "replay.json", {"verified": receipt})
    print(out.name, receipt, "replay", replay, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "trained",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--small", action="store_true")
    run(**vars(p.parse_args()))
