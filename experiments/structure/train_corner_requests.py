"""Train the same vector generator with and without in-loop length allocation."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import train_panel_vectors as base
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from train_reachable_vertex import prepare
from train_receiver import shape_targets

from experiments.structure import corner_requests as corner
from experiments.structure import train_sewn_spacing as prior_fit
from experiments.structure.train_sewn_spacing import FREE, create, old, same

SPEC = Path("docs/corner-requests.md")
STUDY = "corner_fit"
MODES = ("signal", "coupled")


def stamp(prior):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "vectors": digest(Path(base.__file__)),
        "modules": [digest(Path(m.__file__)) for m in (corner, prior_fit)],
        "helpers": base.helpers(),
        "prior": digest(prior / "done.json"),
        "protocol": digest(prior / "protocol.json"),
    }


def check_rows(rows):
    total = torch.zeros(5, dtype=torch.long)
    for x, _, idx, _, _, y, _ in rows:
        cls = y[:, 0].long()
        if (
            x.shape[1] != 156
            or x[:, 120:127].any()
            or x[:, 149:].any()
            or not y.isfinite().all()
            or y.shape != (len(idx) // 2, 2)
            or (y[:, 0] != cls).any()
            or (cls < 0).any()
            or (cls > 4).any()
            or (y[:, 1] < 0).any()
            or (y[cls == 0, 1] != 0).any()
            or len(idx[:, 0].unique()) != len(idx)
            or len(idx[:, 1].unique()) != len(idx)
        ):
            raise ValueError("Invalid training edges")
        total += torch.bincount(cls, minlength=5)
    return total.tolist()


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
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    rows = shape_targets(cache, data)
    del cache
    classes = check_rows(rows)
    print("training classes", classes, flush=True)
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
        total = {m: torch.zeros(4) for m in modes}
        n = 0

        for ids in chunks:
            a, y, idx, k, c, r, target = base.pack([rows[i] for i in ids])
            top = base.topology([n for i in ids for n in counts[i]], idx, len(a))
            n += len(target)
            ready = corner.features(a, idx, k, c, r)
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = corner.predict(model, a, idx, k, c, r, top, m, ready)
                loss = base.objective(output, y, target, top[1])
                (loss[0] + 0.25 * loss[1:].sum()).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m] += loss.detach()
        if n != (3971 if small else 301662):
            raise ValueError("Stitch count")
        for _, _, sched in models.values():
            sched.step()
        history.append(
            {
                "steps": len(chunks),
                "seams": n,
                "classes": classes,
                "loss": {m: (v / len(chunks)).tolist() for m, v in total.items()},
            }
        )
        print("epoch", epoch + 1, n, flush=True)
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
