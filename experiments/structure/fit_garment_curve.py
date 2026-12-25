"""Fit image-specific monotone responses on the frozen signed-fraction medians."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.structure import fit_panel_amounts as panel

feed = panel.feed
src = panel.src
model = panel.model
old = panel.old
STUDY = "fit_garment_curve"
SPEC = Path("docs/garment-curve.md")
ARMS = ("edge", "hidden", "shuffle", "garment")


def knots(raw):
    start = 0.25 * raw[:, :1].tanh()
    widths = (2 * raw[:, 1:].tanh()).exp() / 8
    return torch.cat((start, start + widths.cumsum(1)), 1)


def sample(points, median):
    if (
        src.K != 129
        or len(points) != len(median)
        or not ((0 <= median) & (median < 129)).all()
    ):
        raise ValueError("Invalid index")
    l = (median // 16).clamp_max(7)
    u = median / 16 - l
    j = torch.arange(len(median))
    return torch.lerp(points[j, l], points[j, l + 1], u)


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(1440, 16), nn.SiLU())
        self.curve = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 9))
        nn.init.zeros_(self.curve[-1].weight)
        nn.init.zeros_(self.curve[-1].bias)

    def forward(self, arm, h, images, owner):
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        v = self.image(torch.zeros_like(images) if arm == "hidden" else images)
        if arm == "edge":
            x = torch.cat((h, v[owner]), dim=1)
            return knots(self.curve(x))
        mean = h.new_zeros(len(v), h.size(1)).index_add_(0, owner, h)
        mean /= torch.bincount(owner, minlength=len(v))[:, None]
        return knots(self.curve(torch.cat((mean, v), dim=1)))[owner]


def fit(arm, cache, x, epochs):
    features, base, labels, groups, offsets, chosen = cache
    median = (base.double().softmax(1).cumsum(1) < 0.5).sum(1).clamp_max(src.K - 1)
    truth = (labels * torch.linspace(0, 1, src.K)).sum(1)
    lookup = chosen
    if arm == "shuffle":
        lookup = chosen[
            torch.randperm(len(chosen), generator=torch.Generator().manual_seed(1212))
        ]
    torch.manual_seed(1212)
    gen = torch.Generator().manual_seed(1212)
    head = Response()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        tally = 0.0
        for ids in torch.randperm(len(chosen), generator=gen).split(64):
            index, owner, _ = panel.batch(ids, offsets, groups)
            z = head(arm, features[index], x[lookup[ids]], owner)
            value = sample(z, median[index])
            errors = F.smooth_l1_loss(value, truth[index], reduction="none", beta=0.02)
            loss = (
                errors.new_zeros(len(ids)).index_add_(0, owner, errors)
                / torch.bincount(owner)
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tally += len(ids) * loss.item()
        sched.step()
        history.append(
            {"epoch": epoch + 1, "mean": tally / len(chosen), "support": len(chosen)}
        )
        print(arm, history[-1], flush=True)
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
        "modules": [old.digest(Path(m.__file__)) for m in (feed, src, old, panel)],
        "helpers": feed.helpers(),
        "plan": model.signature(("anonymous_pattern", "train_pair_readout")),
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
    cache = panel.build(net, x, cfg, data, relations, plain, trained, small)
    if x.shape != (10000, 1440):
        raise ValueError("Visual shape")
    replay = (out / "done.json").exists()
    weights = {}
    history = {}
    for key in ARMS:
        values, history[key] = fit(key, cache, x.float(), 2 if small else 12)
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
