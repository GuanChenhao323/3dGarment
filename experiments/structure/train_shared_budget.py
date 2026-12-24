"""Fit neutral Free drawings with separate or common allowances for incident edges."""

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

from experiments.structure import audit_novel_counts as old
from experiments.structure import motion_dual as aux
from experiments.structure import train_chord_frame as original
from experiments.structure.train_chord_frame import FREE, create, same

SPEC = Path("docs/shared-budget.md")
STUDY = "shared_budget"
MODES = ("independent", "shared")


def stamp(prior):
    return {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "dual": digest(Path(aux.__file__)),
        "control": digest(Path(original.__file__)),
        "vectors": digest(Path(base.__file__)),
        "helpers": base.helpers(),
        "prior": digest(prior / "done.json"),
        "protocol": digest(prior / "protocol.json"),
        "weight": 0.25,
        "radius": 10,
        "steps": 16,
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
    offsets, raw = prepare(net, x, heads(relations, plain, cfg), data, small)
    rows = shape_targets(raw, data)
    del raw
    if len(rows) != (128 if small else 10000) or any(
        (r[5][:, 0] < 0).any() or (r[5][:, 0] > 4).any() for r in rows
    ):
        raise ValueError("Invalid paired data")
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
        activity = {m: torch.zeros(3, dtype=torch.long) for m in modes}
        for ids in chunks:
            a, y, idx, k, c, labels, target = base.pack([rows[i] for i in ids])
            top = base.topology([n for i in ids for n in counts[i]], idx, len(a))
            n += len(target)
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(a, idx, k, c, torch.ones_like(target), False, top)
                loss = base.objective(output, y, target, top[1])
                terms, stats = aux.losses(
                    output[0],
                    idx,
                    output[4],
                    labels,
                    [(len(rows[i][0]), len(rows[i][6])) for i in ids],
                )
                activity[m] += stats
                obj = loss[0] + 0.25 * loss[1:].sum()
                if m != "free":
                    obj = obj + 0.25 * terms[m]
                obj.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m] += torch.cat(
                    (
                        loss.detach(),
                        torch.stack((terms["independent"], terms["shared"])).detach(),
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
                "activity": {m: v.tolist() for m, v in activity.items()},
                "loss": {m: (v / len(chunks)).tolist() for m, v in total.items()},
            }
        )
        print("epoch", epoch + 1, n, flush=True)
    if small and not same(models["free"][0].state_dict(), orig["free"].state_dict()):
        raise ValueError("Free pilot drift")
    if not any(r["activity"]["shared"][0] for r in history) or same(
        models["independent"][0].state_dict(), models["shared"][0].state_dict()
    ):
        raise ValueError("No additional training signal")
    print("activity", history[-1]["activity"], flush=True)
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
