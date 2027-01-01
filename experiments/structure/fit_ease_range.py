"""Fit the S491 Joint model with the same seed and narrower ease support."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read, record_json

from experiments.structure import fit_contact_mixture as parent

SPEC = Path("docs/ease-range.md")
STUDY = "ease_range_fit"
PRIOR = "d284428f750126c78e6551316e205429d28c2439ce4a9f7c834b6c81550b884c"
model = parent.model


class Narrow(model.Predictor):
    def forward(self, x, features, g, img):
        w, mu, s, length = super().forward(x, features, g, img)
        ease = x[:, -1:].bool()
        return (
            w,
            torch.where(ease, mu * 0.2, mu),
            torch.where(ease, 0.0002 + (s - 0.0002) * 0.2, s),
            length,
        )


def optimize(arm, dataset, image, epochs, batch):
    torch.manual_seed(model.SEED)
    if arm != "joint":
        raise ValueError("Joint ablation only")
    net = Narrow()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    x, y, g, owner, mean, sd = dataset
    x = model.normalize(x, mean, sd)
    history = []
    for epoch in range(epochs):
        total = 0.0
        for idx in parent.batches(owner, len(image), batch):
            _, local = torch.unique(g[idx], return_inverse=True)
            ids, p = torch.unique(owner[idx], return_inverse=True)
            features = image[ids] if arm != "blind" else torch.zeros_like(image[ids])
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[idx], features, local, p, y[idx], arm != "separate")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite interval loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        history.append(total / len(x))
        print(arm, epoch + 1, round(history[-1], 5), flush=True)
    return {"weights": net.state_dict(), "mean": mean, "sd": sd}, history


def restore(root, receipt):
    path = root / STUDY
    out = path / "all"
    rec = read(out / "done.json")
    protocol = read(path / "protocol.json")
    f = out / "joint.pt"
    if not (
        digest(out / "done.json") == receipt
        and rec["source"] == digest(path / "protocol.json")
        and digest(f) == rec["weights"]
        and protocol["code"] == digest(Path(__file__))
        and protocol["spec"] == digest(SPEC)
        and protocol["prior"] == PRIOR
    ):
        raise ValueError("Fit changed")
    state = torch.load(f, map_location="cpu", weights_only=True)
    net = Narrow()
    net.load_state_dict(state["weights"])
    return net.eval(), state["mean"], state["sd"]


def run(root, paired, features, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(
        paired / "paired.json"
    ) != parent.base.PAIRED or not root.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Training split")
    path = root / STUDY
    out = path / ("all" if full else "first")
    if (full and not (path / "first/done.json").exists()) or (
        published and not (out / "done.json").exists()
    ):
        raise ValueError("No prior")
    original = parent.restore(root, PRIOR)["joint"]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        path / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "spec": digest(SPEC),
            "prior": PRIOR,
            "training": parent.config(paired),
        },
    )
    n, epochs, batch = (10000, 12, 128) if full else (128, 2, 32)
    visual = parent.images(root, features, tower, cells, n)
    dataset = parent.training(paired, n)
    x, y, g, _, mean, sd = dataset
    ease = y[x[:, -1].bool(), 0].double()
    values, counts = torch.unique(ease, return_counts=True)
    stats = {
        "count": len(ease),
        "unique": len(values),
        "lo": round(float(values.min()), 6),
        "hi": round(float(values.max()), 6),
        "mode": round(float(values[counts.argmax()]), 6),
        "frequency": int(counts.max()),
    }
    if full and not (
        len(y) == 74851
        and g.max() == 58282
        and list(stats.values()) == [22573, 101, 0.0, 0.1, 0.05, 4769]
        and torch.equal(original[1], mean)
        and torch.equal(original[2], sd)
    ):
        raise ValueError("Changed training data")
    state, history = optimize("joint", dataset, visual, epochs, batch)
    f = out / "joint.pt"
    parent.base.save(f, lambda buf: torch.save(state, buf))
    record_json(
        out / "done.json",
        {
            "source": digest(path / "protocol.json"),
            "n": n,
            "weights": digest(f),
            "loss": history,
            "ease": stats,
        },
    )
    print(STUDY, n, stats, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features", "tower", "cells"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
