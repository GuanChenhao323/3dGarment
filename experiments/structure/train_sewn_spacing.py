"""Train a matched pair of seam-spacing and within-edge losses on the Free inputs."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import train_panel_vectors as base
from predict_stitch_program import digest, read, record_json
from torch.nn import functional as F

from experiments.structure import audit_novel_counts as old

SPEC = Path("docs/sewn-spacing-training.md")
STUDY = "sewn_spacing"
MODES = ("chord", "spacing")
FREE = "2f6b5fa9b194ebb5f6c46f4563496d4ad8618e052b0d4dc4986c2069e2467d2f"


def pair_indices(top):
    panel, nxt, sewn, counts = top
    starts = torch.where(sewn)[0]
    panel_id = panel[starts].numpy()
    sizes = np.bincount(panel_id, minlength=len(counts))
    offset = sizes.cumsum() - sizes
    # Group equal sizes so that we do not build a batch-square matrix.
    indices = []
    for n in np.unique(sizes):
        if n >= 2:
            idx = np.triu_indices(n, k=1)
            groups = offset[sizes == n, None]
            indices.append(np.stack([groups + i for i in idx], axis=-1).reshape(-1, 2))
    if not indices:
        return torch.zeros((0, 2, 2), dtype=torch.long)
    pairs = starts[torch.from_numpy(np.concatenate(indices))]
    if not torch.equal(panel[pairs[:, 0]], panel[pairs[:, 1]]) or len(pairs) != int(
        (sizes * (sizes - 1) // 2).sum()
    ):
        raise ValueError("Wrong pair grouping")
    return torch.stack((pairs, nxt[pairs]), dim=2)


def penalties(x, y, pairs):
    if not len(pairs):
        return dict.fromkeys(MODES, x.sum() * 0.0)
    t = y.sinh() * 120.0
    left, right = pairs.unbind(1)
    a = left[:, :, None]
    b = right[:, None, :]
    mask = a != b

    def loss(i, j):
        error = ((x[i] - x[j]).norm(dim=-1) - (t[i] - t[j]).norm(dim=-1)) / 120.0
        return F.smooth_l1_loss(
            error, torch.zeros_like(error), beta=0.1, reduction="none"
        )

    spacing = (loss(a, b) * mask).sum((1, 2)) / mask.sum((1, 2))
    chord = loss(pairs[:, :, 0], pairs[:, :, 1]).mean(1)
    return {"spacing": spacing.mean(), "chord": chord.mean()}


def stamp(prior):
    return {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "vectors": digest(Path(base.__file__)),
        "helpers": base.helpers(),
        "prior": digest(prior / "done.json"),
        "protocol": digest(prior / "protocol.json"),
        "distance_unit": 120,
        "beta": 0.1,
        "weight": 0.125,
    }


def create(n):
    torch.manual_seed(base.SEED)
    model = base.Vectors()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n, eta_min=0.0003)
    return model, opt, sched


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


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
    print("rows", len(rows), flush=True)
    modes = ("free", *MODES) if small else MODES
    models = {m: create(len(orders)) for m in modes}
    history = []
    for epoch, h in enumerate(orders):
        chunks = base.batches(offsets, epoch)
        if base.order_hash(chunks) != h:
            raise ValueError("Changed batches")
        total = {m: torch.zeros(6) for m in modes}
        n = 0
        pairs_seen = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = base.pack([rows[i] for i in ids])
            top = base.topology([n for i in ids for n in counts[i]], idx, len(a))
            n += len(target)
            pairs = pair_indices(top)
            pairs_seen += len(pairs)
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(a, idx, k, c, r, False, top)
                loss = base.objective(output, y, target, top[1])
                aux = penalties(output[0], y, pairs)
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
                        torch.stack((aux["chord"], aux["spacing"])).detach(),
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
                "edge_pairs": pairs_seen,
                "loss": {m: (v / len(chunks)).tolist() for m, v in total.items()},
            }
        )
        print("epoch", epoch + 1, n, pairs_seen, flush=True)
    if not small and any(h["seams"] != 301662 for h in history):
        raise ValueError("Changed training stream")
    if small and not same(models["free"][0].state_dict(), orig["free"].state_dict()):
        raise ValueError("Free pilot drift")
    weights = {}
    for m in MODES:
        state = models[m][0].state_dict()
        dest = out / (m + ".pt")
        if dest.exists():
            if not same(state, torch.load(dest, map_location="cpu", weights_only=True)):
                raise ValueError("Changed replay")
        else:
            torch.save(state, dest)
        weights[m] = digest(dest)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "replay": small,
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
