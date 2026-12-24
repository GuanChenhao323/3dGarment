"""Learn relative panel extent on training pairs that differ in stitch incidence."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import train_panel_vectors as base
from predict_stitch_program import digest, read, record_json
from torch.nn import functional as F

from experiments.structure import audit_novel_counts as old
from experiments.structure import train_chord_frame as original

SPEC = Path("docs/panel-extent.md")
STUDY = "panel_extent"
MODES = ("solo", "relative")
FREE = "2f6b5fa9b194ebb5f6c46f4563496d4ad8618e052b0d4dc4986c2069e2467d2f"


def supports(x, panel, n):
    """Support values of centered vertices in 16 fixed directions."""

    def extreme(values, kind):
        ids = panel[:, None].expand_as(values)
        return values.new_zeros((n, values.shape[1])).scatter_reduce(
            0, ids, values, reduce=kind, include_self=False
        )

    center = (extreme(x, "amin") + extreme(x, "amax")) * 0.5
    phi = torch.arange(16, dtype=x.dtype, device=x.device) * (torch.pi / 8)
    directions = torch.stack((phi.cos(), phi.sin()))
    return extreme((x - center[panel]) @ directions, "amax")


def conflicts(adj):
    """A transposition preserves mutual edges. Check loops and all other neighbors."""
    if adj.ndim != 2 or not torch.equal(adj, adj.T):
        raise ValueError("Expected undirected multigraph")
    n = len(adj)
    i = torch.arange(n)
    different = adj[:, None, :] != adj[None, :, :]
    different[i, :, i] = False
    different[:, i, i] = False
    loops = adj.diag()
    return different.any(2) | (loops[:, None] != loops[None, :])


def choose(h, adj):
    dist = (h[:, None, :] - h[None, :, :]).square().mean(2).sqrt()
    if not torch.isfinite(dist).all():
        raise ValueError("Non-finite target shape")
    best, j = dist.masked_fill(~conflicts(adj) | (dist < 0.001), torch.inf).min(1)
    i = torch.where(torch.isfinite(best))[0]
    return torch.stack((i, j[i]), 1), best[i].clamp_min(20)


def prepare(row, counts):
    _, y, idx, *_ = row
    panel = base.topology(counts, idx, len(y))[0]
    n = len(counts)
    left, right = panel[idx[:, 0]].reshape(-1, 2).T
    adj = torch.bincount(left * n + right, minlength=n * n).reshape(n, n)
    adj = adj + adj.T
    adj.diagonal().floor_divide_(2)
    h = supports(y.sinh() * 120, panel, n)
    pairs, s = choose(h, adj)
    return h, pairs, s


def batch(records):
    targets, pairs, scale = zip(*records, strict=True)
    offsets = np.cumsum([0] + [len(t) for t in targets[:-1]])
    return (
        torch.cat(targets),
        torch.cat([p + int(i) for p, i in zip(pairs, offsets, strict=True)]),
        torch.cat(scale),
    )


def penalties(h, target, pairs, scale):
    if not len(pairs):
        return dict.fromkeys(MODES, h.sum() * 0)
    diff = (h - target)[pairs] / scale[:, None, None]

    def smooth(x):
        return F.smooth_l1_loss(x, torch.zeros_like(x), beta=0.1)

    return {"solo": smooth(diff), "relative": smooth((diff[:, 0] - diff[:, 1]) * 0.5)}


def stamp(prior):
    return {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "vectors": digest(Path(base.__file__)),
        "helpers": base.helpers(),
        "prior": digest(prior / "done.json"),
        "protocol": digest(prior / "protocol.json"),
        "control": digest(Path(original.__file__)),
        "directions": 16,
        "floor": 20,
        "beta": 0.1,
        "weight": 0.125,
    }


def run(features, data, serial, plain, relations, fit, prior, root, small):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / STUDY / ("small" if small else "full")
    net, x, cfg = base.backbone(features, data, serial, plain, "train")
    orig, is_small = base.load(prior, cfg, plain, relations, fit)
    protocol = read(prior / "protocol.json")
    orders = protocol["orders"]
    tag = stamp(prior)
    if (
        is_small != small
        or protocol["seed"] != base.SEED
        or len(orders) != (2 if small else 18)
    ):
        raise ValueError("Incorrect control")
    if not small:
        pilot = out.parent / "small"
        s = read(pilot / "protocol.json")
        done = read(pilot / "done.json")
        if (
            tag["prior"] != FREE
            or done["source"] != digest(pilot / "protocol.json")
            or not done["replay"]
            or any(s[k] != v for k, v in tag.items() if k not in ("prior", "protocol"))
        ):
            raise ValueError("Need exact pilot")
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", tag)
    offsets, rows = base.cache_rows(net, x, cfg, data, plain, relations, fit, small)
    if len(rows) != (128 if small else 10000):
        raise ValueError("Rows")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    counts = [base.sizes(seq[i:j]) for i, j in pairwise(offsets)]
    records = [prepare(r, c) for r, c in zip(rows, counts, strict=True)]
    coverage = {
        "designs": sum(bool(len(r[1])) for r in records),
        "pairs": sum(len(r[1]) for r in records),
        "panels": sum(len(r[0]) for r in records),
    }
    if not coverage["pairs"]:
        raise ValueError("No informative panel pairs")
    print("rows", len(rows), coverage, flush=True)
    modes = ("free", *MODES) if small else MODES
    models = {m: original.create(len(orders)) for m in modes}
    history = []
    for epoch, h in enumerate(orders):
        chunks = base.batches(offsets, epoch)
        if base.order_hash(chunks) != h:
            raise ValueError("Changed batches")
        total = {m: torch.zeros(6) for m in modes}
        n = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = base.pack([rows[i] for i in ids])
            top = base.topology([n for i in ids for n in counts[i]], idx, len(a))
            n += len(target)
            prepared = batch([records[i] for i in ids])
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(a, idx, k, c, r, False, top)
                loss = base.objective(output, y, target, top[1])
                aux = penalties(supports(output[0], top[0], len(top[3])), *prepared)
                obj = loss[0] + 0.25 * loss[1:].sum()
                if m != "free":
                    obj = obj + 0.125 * aux[m]
                obj.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m] += torch.cat(
                    (
                        loss.detach(),
                        torch.stack((aux["solo"], aux["relative"])).detach(),
                    )
                )
        if n != (3971 if small else 301662):
            raise ValueError("Stitch count")
        for _, _, sched in models.values():
            sched.step()
        history.append(
            {
                "steps": len(chunks),
                "seams": n,
                "loss": {m: (v / len(chunks)).tolist() for m, v in total.items()},
            }
        )
        print("epoch", epoch + 1, n, flush=True)
    if small and not original.same(
        models["free"][0].state_dict(), orig["free"].state_dict()
    ):
        raise ValueError("Free pilot drift")
    weights = {}
    for m in MODES:
        state = models[m][0].state_dict()
        dest = out / (m + ".pt")
        if dest.exists():
            if not original.same(
                state, torch.load(dest, map_location="cpu", weights_only=True)
            ):
                raise ValueError("Changed replay")
        else:
            torch.save(state, dest)
        weights[m] = digest(dest)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "replay": small,
            "coverage": coverage,
            "weights": weights,
            "history": history,
        },
    )
    print(out.name, digest(out / "done.json"), flush=True)


def load(root, prior):
    out = root / STUDY / "full"
    done = read(out / "done.json")
    if (
        read(out / "protocol.json") != stamp(prior)
        or done["source"] != digest(out / "protocol.json")
        or len(done["history"]) != 18
        or digest(prior / "done.json") != FREE
    ):
        raise ValueError("Fit drift")
    models = {}
    for k in MODES:
        p = out / (k + ".pt")
        if digest(p) != done["weights"][k]:
            raise ValueError("Changed weights")
        model = base.Vectors()
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        models[k] = model.eval()
    return models


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "root",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--small", action="store_true")
    run(**vars(p.parse_args()))
