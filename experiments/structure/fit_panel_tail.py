"""Keep absent costs fixed and emphasize difficult panels inside each design."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from torch import nn

from experiments.structure import fit_count_prefix as prior

height = prior.height
reg = height.reg
HIST = prior.HIST
inventory = prior.inventory
SPEC = Path("docs/panel-tail-training.md")
STUDY = "panel_tail_fit"
ARMS = ("incident", "permuted")


def assignment(keys, active):
    labels = [k[0] for k in keys if len(k) == 1]
    slots = {k: i for i, k in enumerate(labels)}
    masks = np.array([len(k) == 1 for k in keys])
    loops = np.array([len(k) == 2 and k[0] == k[1] for k in keys])
    ids = np.array([[slots[k[0]], slots[k[-1]]] for k in keys])
    dummy = len(labels)
    used = active[:, masks]
    if not used.any(1).all():
        raise ValueError("Empty design")
    if not np.all(~active[:, :, None] | used[:, ids]):
        raise ValueError("Unowned bundle")
    owners = np.where(active[:, :, None], ids, dummy)
    shifted = owners.copy()
    rng = np.random.default_rng(1507)
    for i, row in enumerate(active):
        for q in (loops, ~loops & ~masks):
            loc = np.flatnonzero(row & q)
            shifted[i, loc] = owners[i, rng.permutation(loc)]
    if not np.array_equal(np.sort(owners, axis=1), np.sort(shifted, axis=1)):
        raise ValueError("Degree drift")
    changed = (shifted != owners).any(2)
    stats = {
        "panels": int(used.sum()),
        "bundles": int(active[:, ~masks].sum()),
        "moved": int(changed.sum()),
        "affected": int(changed.any(1).sum()),
    }
    return (
        {k: torch.from_numpy(v) for k, v in zip(ARMS, (owners, shifted), strict=True)},
        torch.from_numpy(used),
        stats,
    )


def charge(loss, owners, n):
    result = loss.new_zeros((len(loss), n + 1))
    for j in range(2):
        result = result.scatter_add(1, owners[:, :, j], loss * 0.5)
    return result


def risk(loss, owners, used):
    bills = charge(loss, owners, used.shape[1])
    active = bills[:, :-1]
    n = used.sum(1)
    k = (n + 3) // 4
    ranked = torch.sort(
        active.masked_fill(~used, -1.0), dim=1, descending=True, stable=True
    ).values
    largest = ranked.masked_fill(
        torch.arange(ranked.shape[1])[None, :] >= k[:, None], 0.0
    ).sum(1)
    return bills[:, -1] + 0.5 * (active.sum(1) + largest * n / k)


def per_key(model, x, y):
    z = model.net(x)
    group = model.group.expand(len(x), -1)
    shift = torch.full(y.shape, -torch.inf).scatter_reduce_(
        1, group, z.detach(), "amax"
    )
    logits = z - shift.gather(1, group)
    normal = torch.zeros_like(shift).scatter_add_(1, group, logits.exp())
    return normal.log() - logits.gather(1, y)


def run(
    features, data, serial, plain, paired, root, tower, cells, arm, full, published
):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    part = "all" if full else "first"
    m, parent = inventory(root, part)
    n = parent["n"]
    if n != (10000 if full else 128):
        raise ValueError("Changed corpus")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": height.stamp(root, features, tower, cells, cfg),
        "models": HIST,
        "arm": arm,
        "inventory": digest(Path(prior.__file__)),
        "height": digest(Path(height.__file__)),
    }
    out = root / (STUDY + "_" + arm)
    if not published:
        out.mkdir(exist_ok=True)
        if not (out / "protocol.json").exists():
            record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol drift")
    h = digest(out / "protocol.json")
    if full and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing pilot")
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Labels changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as shap:
        bank, width, ids, t, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            shap["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if reg.compact([keys, vocab, bank, width, ids.tolist(), stats]) != reg.compact(
        [m[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")]
    ):
        raise ValueError("Changed vocabulary")
    target = t["typed"]

    active = y.numpy() != np.cumsum([0] + list(map(len, vocab[:-1])))[None, :]
    owners, used, stats = assignment(keys, active)
    ownership = owners[arm]
    x, state = reg.visual(features, tower, cells, "train", n)
    if any(
        not np.array_equal(
            a, np.load(root / "regional_fit" / part / (k + ".npy"), allow_pickle=False)
        )
        for k, a in state.items()
    ):
        raise ValueError("Different normalization")

    torch.manual_seed(reg.SEED)
    model = height.network(width, parent["bands"], "height")
    initial = reg.parameters(model)
    if initial != parent["fits"]["height"]["initial"]:
        raise ValueError("Changed initial state")
    orders = parent["orders"]
    if len(orders) != (18 if full else 2):
        raise ValueError("Schedule drift")
    torch.manual_seed(reg.SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    print(arm, n, stats, flush=True)
    for epoch, check in enumerate(orders):
        chunks = reg.batches(offsets, epoch)
        if reg.order_hash(chunks) != check:
            raise ValueError("Changed training order")
        sums = np.zeros(2)
        for batch, idx in enumerate(chunks):
            opt.zero_grad(set_to_none=True)
            first = epoch == batch == 0
            if first:
                with torch.no_grad(), torch.random.fork_rng(devices=[]):
                    base = model.loss(x[idx], target[idx])
            values = per_key(model, x[idx], target[idx])
            if first and not torch.equal(base, values.sum(1).mean()):
                raise ValueError("Baseline drift")
            loss = risk(values, ownership[idx], used[idx]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sums += np.array([loss.item(), values.detach().sum(1).mean().item()]) * len(
                idx
            )
        sched.step()
        hist.append((sums / n).tolist())
        print(arm, epoch + 1, hist[-1], flush=True)
    path = out / part
    ckpt = path / "panel.pt"
    result = {
        "source": h,
        "n": n,
        "assignment": stats,
        "arm": arm,
        "initial": initial,
        "parameters": sum(p.numel() for p in model.parameters()),
        "loss": hist,
        "final": reg.parameters(model),
    }
    if not published:
        path.mkdir(exist_ok=True)
        tmp = ckpt.with_suffix(".pending")
        try:
            with tmp.open("xb") as stream:
                torch.save(model.state_dict(), stream)
            tmp.replace(ckpt)
        finally:
            tmp.unlink(missing_ok=True)
        record_json(path / "done.json", {**result, "checkpoint": digest(ckpt)})
    if read(path / "done.json") != {**result, "checkpoint": digest(ckpt)}:
        raise ValueError("Fit replay drift")
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    if reg.parameters(model) != result["final"]:
        raise ValueError("Invalid fitted weights")
    print(STUDY + "_" + arm, part, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in height.ARGS:
        cli.add_argument(k, type=Path)
    cli.add_argument("arm", choices=ARMS)
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
