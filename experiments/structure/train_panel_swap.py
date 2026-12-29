"""Fit the same Neighbor correction with and without a panel swap cost."""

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

from experiments.structure import panel_feedback as head
from experiments.structure import panel_swap_loss as swap
from experiments.structure import train_corner_requests as source
from experiments.structure.train_panel_feedback import create

SPEC = Path("docs/panel-swap-loss.md")
STUDY = "panel_swap_fit"
MODES = swap.MODES
same = source.same


def stamp(root, prior):
    return {
        "code": digest(Path(__file__)),
        "module": digest(Path(head.__file__)),
        "loss": digest(Path(swap.__file__)),
        "optimizer": digest(Path(__file__).with_name("train_panel_feedback.py")),
        "spec": digest(SPEC),
        "corner": digest(root / source.STUDY / "full/done.json"),
        "dependencies": source.stamp(prior),
    }


def run(features, data, serial, plain, relations, fit, prior, root, small):
    source.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    full = prior.parent / "full"
    frozen = source.load(root, full)["coupled"].requires_grad_(False)
    initial = {k: v.clone() for k, v in frozen.state_dict().items()}
    tag = stamp(root, full)
    out = root / STUDY / ("small" if small else "full")
    if not small:
        pilot = out.parent / "small"
        if (
            read(pilot / "protocol.json") != tag
            or read(pilot / "done.json")["source"] != digest(pilot / "protocol.json")
            or not read(pilot / "done.json")["replay"]
        ):
            raise ValueError("Pilot missing")
    net, x, cfg = base.backbone(features, data, serial, plain, "train")
    _, is_small = base.load(prior, cfg, plain, relations, fit)
    orders = read(prior / "protocol.json")["orders"][:8]
    if small != is_small or len(orders) != (2 if small else 8):
        raise ValueError("Order")
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", tag)
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    rows = shape_targets(cache, data)
    del cache
    classes = source.check_rows(rows)
    print("training classes", classes, flush=True)
    if len(rows) != (128 if small else 10000):
        raise ValueError("Rows")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    counts = [base.sizes(seq[i:j]) for i, j in pairwise(offsets)]
    print("rows", len(rows), flush=True)
    modes = MODES
    models = {m: create(len(orders)) for m in modes}
    history = []
    for epoch, h in enumerate(orders):
        chunks = base.batches(offsets, epoch)
        if base.order_hash(chunks) != h:
            raise ValueError("Changed batches")
        total = {m: torch.zeros(7) for m in modes}
        n = 0

        for ids in chunks:
            a, y, idx, k, c, r, target = base.pack([rows[i] for i in ids])
            top = base.topology([n for i in ids for n in counts[i]], idx, len(a))
            n += len(target)

            cached = head.frozen(frozen, a, idx, k, c, r, top)
            truth = swap.support(120 * y.sinh(), top)
            pairs = swap.comparisons(truth, [len(counts[i]) for i in ids])
            for mode, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(cached, idx, k, c, r, top, "neighbor")
                if (
                    epoch == 0
                    and n == len(target)
                    and not all(
                        torch.equal(v, w)
                        for v, w in zip(output, cached[1], strict=True)
                    )
                ):
                    raise ValueError("Nonzero initialization")
                loss = swap.losses(output, y, target, top, truth, pairs)
                if not loss.isfinite().all():
                    raise ValueError("Nonfinite objective")
                swap.objective(loss, mode).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[mode] += loss.detach()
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
        print(
            "epoch",
            epoch + 1,
            n,
            [v[-2:] for v in history[-1]["loss"].values()],
            flush=True,
        )
    if not small and any(h["seams"] != 301662 for h in history):
        raise ValueError("Changed training stream")

    if not same(initial, frozen.state_dict()):
        raise ValueError("Altered base")
    if same(models["point"][0].state_dict(), models["swap"][0].state_dict()):
        raise ValueError("Inactive control")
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
        read(out / "protocol.json") != stamp(root, prior)
        or done["source"] != digest(out / "protocol.json")
        or len(done["history"]) != 8
    ):
        raise ValueError("Panel swap fit drift")
    models = {}
    for m in MODES:
        f = out / (m + ".pt")
        if digest(f) != done["weights"][m]:
            raise ValueError("Model drift")
        model = head.Feedback()
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        models[m] = model.eval()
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
