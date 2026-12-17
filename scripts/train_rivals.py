"""Rank whole-garment alternatives under exactly the planning count error."""

import argparse
from pathlib import Path

import torch
from marginal_draw import examples
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_profile import labels, network
from train_profile import restore as baseline
from train_remaining_counts import order_hash

METHODS = ("cyclic", "closest")


def opponents(x, y, arm):
    distinct = (y[:, None, :] != y[None, :, :]).any(2)
    if arm == "closest":
        z = F.normalize(x, dim=1)
        score = z @ z.T
    elif arm == "cyclic":
        t = torch.arange(len(x))
        score = -((t[None, :] - t[:, None]) % len(x)).float()
    else:
        raise ValueError("Unknown comparison")
    best = score.masked_fill(~distinct, -torch.inf).argmax(1)
    return torch.where(distinct.any(1), best, torch.arange(len(x)))


def hinge(logits, y, rival, widths):
    p = torch.cat(
        [
            block.sort(dim=1, descending=True).values
            for block in logits.sigmoid().split(widths, dim=1)
        ],
        dim=1,
    )
    diff = rival - y
    d = diff.abs().sum(1)
    margin = (diff * (1 - 2 * p)).sum(1)
    return ((0.5 - margin / d.clamp_min(1)).relu() * (d > 0)).mean()


def spec(root):
    return {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/profile-rivals.md")),
        "baseline": digest(root / "profile_fit/all/done.json"),
        "helpers": signature(
            (
                "train_profile",
                "marginal_draw",
                "train_pair_readout",
                "train_anonymous",
                "train_remaining_counts",
            )
        ),
    }


def restore(root, data, plain, cfg, x, first=False):
    old, w = baseline(root, data, plain, cfg, x, first)
    out = root / "rival_fit"
    path = out / ("first" if first else "all")
    m = read(path / "done.json")
    if (
        spec(root) != read(out / "protocol.json")
        or m["source"] != digest(out / "protocol.json")
        or m["parent"] != digest(root / "profile_fit" / path.name / "done.json")
        or m["widths"] != w["profile"]
    ):
        raise ValueError("Different fit")
    nets = {"profile": old["profile"]}
    for k in METHODS:
        p = path / (k + ".pt")
        if digest(p) != m["fits"][k]["weights"] or len(m["fits"][k]["loss"]) != (
            2 if first else 18
        ):
            raise ValueError("Checkpoint drift")
        net = network(x.size(1), sum(w["profile"]))
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        nets[k] = net.eval()
    return nets, w["profile"]


def train(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    old, w = baseline(root, data, plain, cfg, x, first)
    widths = w["profile"]
    n = 128 if first else 10000
    y, offsets = examples(data, cfg, len(widths))
    a, t = labels(y, n)
    if w != a:
        raise ValueError("Wrong thresholds")
    example = t["profile"]
    out = root / "rival_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", spec(root))
    if not first:
        restore(root, data, plain, cfg, x, True)
    path = out / ("first" if first else "all")
    path.mkdir()
    parent = root / "profile_fit" / path.name / "done.json"
    ref = read(parent)
    orders = ref["orders"]
    fits = {}
    for k in ("profile", *METHODS):
        torch.manual_seed(SEED)
        model = network(x.size(1), sum(widths))
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        losses = []
        for e, code in enumerate(orders):
            chunks = batches(offsets[: n + 1], e)
            if order_hash(chunks) != code:
                raise ValueError("Changed minibatches")
            total = 0.0
            for idx in chunks:
                u, b = x[idx], example[idx]
                opt.zero_grad(set_to_none=True)
                logits = model(u)
                loss = F.binary_cross_entropy_with_logits(logits, b)
                if k != "profile":
                    rivals = b[opponents(u, b, k)]
                    loss = loss + hinge(logits, b, rivals, widths)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            lr.step()
            losses.append(total / n)
            print(k, e + 1, losses[-1], flush=True)
        if k == "profile":
            if losses != ref["fits"][k]["history"] or any(
                not torch.equal(q, v)
                for q, v in zip(model.parameters(), old[k].parameters(), strict=True)
            ):
                raise ValueError("Original training drift")
            continue
        file = path / (k + ".pt")
        torch.save(model.state_dict(), file)
        fits[k] = {"loss": losses, "weights": digest(file)}
    record_json(
        path / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "parent": digest(parent),
            "widths": widths,
            "fits": fits,
        },
    )
    restore(root, data, plain, cfg, x, first)
    print("sealed", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
