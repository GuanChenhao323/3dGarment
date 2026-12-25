"""Learn a correction with a local consequence cost from training declarations."""

import argparse
import hashlib
import random
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, draw
from probe_mate_length import curve

from experiments.structure import fit_paired_roles as paired

old = paired.old
src = paired.src
feed = paired.feed
model = paired.model
Correction = paired.Correction
SPEC = Path("docs/action-consequence.md")
STUDY = "fit_action_consequence"
ARMS = ("ce", "flat", "permuted", "local")
CONTROL = {
    "small": "4b02a7f694edeaa0faefad5e8234c092c6dea934ed37ca6568a71f555bec9ee0",
    "full": "07e215e3b8928e206d9bee836aa6777253916627671c2517d08f28de14ec7669",
}


def residual(length, ratios, code, u):
    """Three total-preserving hypothetical allocations in original side order."""
    if (
        not torch.isfinite(length).all()
        or (length < 0).any()
        or (ratios < 1).any()
        or (u < 1).any()
        or (code < 0).any()
        or (code > 4).any()
    ):
        raise ValueError("Invalid seam")
    a, b = ratios.unbind(1)
    x = length[:, None] * torch.stack(
        (torch.full_like(a, 0.5), a / (1 + a), 1 / (1 + b)), 1
    )
    y = length[:, None] - x
    flip = ((code == 2) | (code == 4))[:, None]
    donor = torch.where(flip, y, x)
    receiver = torch.where(flip, x, y)
    h = donor / u[:, None] - receiver
    ease = torch.maximum(h, receiver - donor).clamp_min(0)
    return torch.where(
        (code == 0)[:, None],
        (x - y).abs(),
        torch.where((code < 3)[:, None], ease, h.abs()),
    )


def costs(h, code):
    above = (h - 3).clamp_min(0)
    q = above / (3 + above)
    role = (code - 2).clamp_min(0)
    c = (q - q.gather(1, role[:, None])).clamp_min(0)
    if not torch.isfinite(c).all():
        raise ValueError("Nonfinite penalty")
    return c.float()


def shuffle(x, code):
    rng = torch.Generator().manual_seed(1212)
    y = x.clone()
    for k in range(5):
        j = torch.where(code == k)[0]
        y[j] = x[j[torch.randperm(len(j), generator=rng)]]
    return y


def penalty(logits, c, owner, n):
    z = (logits.softmax(1) * c).sum(1)
    return (
        z.new_zeros(n).index_add_(0, owner, z) / torch.bincount(owner, minlength=n)
    ).mean()


@torch.no_grad()
def make_costs(cache, data, reader):
    features, _, roles, ids, peers = cache
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        steps = f["steps"]
        geometry = f["values"]
        offsets = f["offsets"][: len(peers) + 1]
    program = np.load(data / "program.npy", allow_pickle=False)
    length = []
    medians = []
    labels = []
    for i, (a, b) in enumerate(pairwise(offsets)):
        tokens = steps[a:b, 0].tolist()
        values = np.sinh(geometry[a:b].astype(np.float64)) * SCALE
        obj, order = draw(tokens, steps[a:b, 4], values)
        panels = {p["name"]: p for p in obj["panels"]}
        if len(order) != int(ids[i + 1] - ids[i]):
            raise ValueError("Coverage changed")
        for x, y, _ in obj["stitches"]:
            length.append(sum(float(curve(panels[n], j).length()) for n, j in (x, y)))
        labels.append(program[a:b][order])
        z = reader.layer[-1](features[ids[i] : ids[i + 1]])[:, :, 2:]
        medians.append(
            (z.double().softmax(2).cumsum(2) < 0.5).sum(2).clamp_max(feed.K - 1)
        )
        if (i + 1) % 2000 == 0:
            print("train allocations", i + 1, flush=True)
    target = torch.from_numpy(np.concatenate(labels))
    code = target[:, 0].long()
    if not torch.equal(roles, (code - 2).clamp_min(0)):
        raise ValueError("Declaration changed")
    ratios = (
        1
        / (
            1
            - feed.LOW
            - torch.cat(medians).double() * (feed.HIGH - feed.LOW) / (feed.K - 1)
        )
    ).clamp(1.1, 3.0)
    h = residual(
        torch.tensor(length, dtype=torch.double),
        ratios,
        code,
        target[:, 1].double().exp(),
    )
    local = costs(h, code)
    flat = (roles[:, None] != torch.arange(3)[None, :]).float()
    if not (local <= flat).all():
        raise ValueError("Target penalty")
    controls = {
        "flat": flat,
        "local": local,
        "permuted": shuffle(local, code),
        "ce": torch.zeros_like(local),
    }
    audit = {
        "hash": hashlib.sha256(local.numpy().tobytes()).hexdigest(),
        "support": torch.bincount(code, minlength=5).tolist(),
        "penalized": [int((local[code == k] > 0).sum()) for k in range(5)],
        "options": int(flat.sum()),
    }
    print(audit, flush=True)
    return controls, audit


def fit(arm, cache, x, epochs, cost):
    features, base, labels, offsets, peers = cache
    torch.manual_seed(1212)
    rng = random.Random(1212)
    gen = torch.Generator().manual_seed(1212)
    head = Correction()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        partners = torch.tensor(
            [rng.choice(opts) if opts else i for i, opts in enumerate(peers)]
        )
        tally = torch.zeros(2, dtype=torch.float64)
        count = 0
        for ids in torch.randperm(len(peers), generator=gen).split(64):
            selected, index, owner = paired.batch(ids, partners, offsets)
            both = torch.cat((owner, owner + len(ids)))
            z = head(features[index], base[index], x[selected], both)
            ce, extra, valid = paired.batch_loss(z, labels[index], owner, len(ids))
            risk = penalty(z[: len(owner)], cost[index[: len(owner)]], owner, len(ids))
            loss = ce + 0.25 * extra[0]
            if arm != "ce":
                loss = loss + risk
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            tally += len(ids) * torch.stack((ce.detach(), risk.detach()))
            count += valid
        if count != sum(bool(g) for g in peers):
            raise ValueError("Changed pair count")
        sched.step()
        history.append(
            {"epoch": epoch + 1, "pairs": count, "means": (tally / len(peers)).tolist()}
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
        "modules": [
            old.digest(Path(m.__file__)) for m in (feed, src, old, paired, model)
        ],
        "control": CONTROL,
        "extra": model.signature(("probe_mate_length", "anonymous_pattern")),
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
    cache = paired.build(net, x, cfg, data, relations, plain, trained, small)
    if x.shape != (10000, 1440):
        raise ValueError("Visual shape")
    controls, audit = make_costs(
        cache, data, feed.load(trained, cfg, plain, relations)["separate"]
    )
    baseline = root / paired.STUDY / out.name
    if (
        old.digest(baseline / "done.json") != CONTROL[out.name]
        or old.digest(baseline / "ce.pt")
        != old.read(baseline / "done.json")["weights"]["ce"]
    ):
        raise ValueError("Different CE control")
    replay = (out / "done.json").exists()
    weights = {}
    history = {}
    for key in ARMS:
        values, history[key] = fit(
            key, cache, x.float(), 2 if small else 12, controls[key]
        )
        if key == "ce":
            prior = torch.load(
                baseline / "ce.pt", map_location="cpu", weights_only=True
            )
            if set(values) != set(prior) or any(
                not torch.equal(w, prior[k]) for k, w in values.items()
            ):
                raise ValueError("Failed to reproduce S224 CE")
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
            "audit": audit,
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
