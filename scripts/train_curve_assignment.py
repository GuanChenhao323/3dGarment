"""Train a sampled contour head with or without a graph-compatible assignment loss."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import FREE
from curve_assignment_loss import (
    INTERVALS,
    SAMPLES,
    TIE,
    auxiliary,
    choices,
    sample,
    structure,
)
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_anonymous import SEED, batches
from train_closed_lengths import cache_rows
from train_pair_readout import backbone
from train_panel_vectors import Vectors, helpers, load, objective, sizes, topology
from train_receiver import pack
from train_remaining_counts import order_hash

MODES = ("shape", "graph")


def prepared(net, x, cfg, data, plain, relations, fit, first):
    captured = []

    def collect(_, args, output):
        _, kind, values = output
        captured.append(
            (args[1][:, :, 0].clone(), kind.argmax(2), values[:, :, 2:6].clone())
        )

    handle = net.register_forward_hook(collect)
    try:
        offsets, rows = cache_rows(net, x, cfg, data, plain, relations, fit, first)
    finally:
        handle.remove()
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        steps, values = f["steps"], f["values"]
    counts = [sizes(steps[i:j, 0]) for i, j in pairwise(offsets)]
    controls = [None] * len(rows)
    targets = [None] * len(rows)
    plans = [None] * len(rows)
    compiled = {}
    for ids, (seq, kind, par) in zip(batches(offsets, 0), captured, strict=True):
        for j, i in enumerate(ids):
            lo, hi = offsets[i : i + 2]
            tokens = seq[j, : hi - lo]
            if not torch.equal(tokens, torch.from_numpy(steps[lo:hi, 0])):
                raise ValueError("Hook order")
            keep = tokens >= FREE
            k = kind[j, : hi - lo][keep]
            c = 60 * par[j, : hi - lo][keep].sinh()
            _, y, idx, known, ctl, *_ = rows[i]
            a = idx[:, 0]
            if not torch.equal(k[a], known) or not torch.allclose(
                c[a], ctl, rtol=1e-6, atol=1e-6
            ):
                raise ValueError("Frozen sewn curves changed")
            controls[i] = (k, c)
            actual = torch.from_numpy(steps[lo:hi, -1])[keep]
            gold = 60 * torch.from_numpy(values[lo:hi, 2:6])[keep].sinh()
            top = topology(counts[i], idx, len(y))
            targets[i] = sample(y.sinh() * 120, top, actual, gold)
            key = structure(counts[i], idx)
            if key not in compiled:
                compiled[key] = choices(key)
            plans[i] = compiled[key]
    print("cached", len(rows), len(compiled), sum(map(len, counts)), flush=True)
    return offsets, rows, counts, controls, targets, plans


def protocol(cfg, base):
    return {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/curve-assignment-training.md")),
        "helpers": {
            **helpers(),
            **signature(
                (
                    "train_panel_vectors",
                    "plan_conditional_links",
                    "curve_assignment_loss",
                    "factor_panel_matches",
                    "train_receiver",
                    "train_reachable_vertex",
                )
            ),
        },
        "base": digest(base / "done.json"),
        "paired": cfg["paired"],
        "modes": list(MODES),
        "seed": SEED,
        "samples": SAMPLES,
        "intervals": INTERVALS,
        "tie": TIE,
        "gap_weight": 1,
        "distance_dtype": "float64",
        "weight": 0.25,
    }


def restore(cfg, base, out):
    m = read(out / "done.json")
    if not (
        read(out / "protocol.json") == protocol(cfg, base)
        and m["source"] == digest(out / "protocol.json")
        and len(m["history"]) == len(m["orders"])
        and (m["orders"] == cfg["orders"] if not m["small"] else len(m["orders"]) == 2)
    ):
        raise ValueError("Training protocol drift")
    nets = {}
    for mode in MODES:
        f = out / (mode + ".pt")
        if digest(f) != m["weights"][mode]:
            raise ValueError("Model changed")
        model = Vectors()
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets[mode] = model.eval()
    return nets, m["small"]


def run(features, data, serial, plain, relations, receiver, vectors, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    level = "small" if first else "full"
    base = vectors / level
    fit = receiver / level
    old, short = load(base, cfg, plain, relations, fit)
    out = root / "curve_assignment_v2" / level
    if short != first or len(cfg["orders"]) != 18:
        raise ValueError("Archive mismatch")
    if not first and not restore(cfg, vectors / "small", out.parent / "small")[1]:
        raise ValueError("Pilot missing")
    offsets, rows, counts, controls, targets, plans = prepared(
        net, x, cfg, data, plain, relations, fit, first
    )
    orders = read(base / "protocol.json")["orders"]
    if len(rows) != (128 if first else 10000) or len(orders) != (2 if first else 18):
        raise ValueError("Split")
    out.mkdir(parents=True, exist_ok=False)
    record_json(out / "protocol.json", protocol(cfg, base))
    models = {}
    for m in ("free", *MODES) if first else MODES:
        torch.manual_seed(SEED)
        model = Vectors()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        models[m] = model, opt, sched
    history = []
    for e, h in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != h:
            raise ValueError("Order mismatch")
        total = {m: torch.zeros(6) for m in models}
        n = active = panels = 0
        peaks = dict.fromkeys((*MODES, "target"), 0.0)
        for ids in chunks:
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            top = topology([n for i in ids for n in counts[i]], idx, len(a))
            ref = torch.cat([targets[i] for i in ids])
            peaks["target"] = max(peaks["target"], ref.abs().max().item())
            kind = torch.cat([controls[i][0] for i in ids])
            params = torch.cat([controls[i][1] for i in ids])
            programs = [plans[i] for i in ids]
            panels += len(ref)
            n += len(target)
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(a, idx, k, c, r, False, top)
                loss = objective(output, y, target, top[1])
                obj = loss[0] + 0.25 * loss[1:].sum()
                diag = excess = torch.zeros(())
                if m != "free":
                    samples = sample(output[0], top, kind, params)
                    peaks[m] = max(peaks[m], samples.detach().abs().max().item())
                    diag, excess, num = auxiliary(
                        samples, ref, programs if m == "graph" else None
                    )
                    active += num
                    obj = obj + (0.25 * diag + excess) / 120
                obj.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m][:4] += loss.detach()
                total[m][4] += diag.detach()
                total[m][5] += excess.detach()
        if n != (3971 if first else 301662) or active < 1:
            raise ValueError("Lost training data")
        for _, _, sched in models.values():
            sched.step()
        summary = {m: (v / len(chunks)).tolist() for m, v in total.items()}
        if (
            first
            and summary["free"][:4]
            != read(base / "done.json")["history"][e]["loss"]["free"]
        ):
            raise ValueError("Free losses changed")
        history.append(
            {
                "seams": n,
                "panels": panels,
                "active": active,
                "peak_abs_mm": peaks,
                "steps": len(chunks),
                "loss": summary,
            }
        )
        torch.save(
            {
                "history": history,
                "protocol": digest(out / "protocol.json"),
                "models": {
                    m: [z.state_dict() for z in triple] for m, triple in models.items()
                },
                "rng": torch.get_rng_state(),
            },
            out / f"epoch_{e + 1:02d}.pt",
        )
        print(
            e + 1,
            n,
            active,
            {m: round(t, 2) for m, t in peaks.items()},
            {m: [round(t, 6) for t in v[-2:]] for m, v in summary.items()},
            flush=True,
        )
    if first and any(
        not torch.equal(a, b)
        for a, b in zip(
            models["free"][0].parameters(), old["free"].parameters(), strict=True
        )
    ):
        raise ValueError("Free weights changed")
    weights = {}
    for m in MODES:
        f = out / (m + ".pt")
        torch.save(models[m][0].state_dict(), f)
        weights[m] = digest(f)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "small": first,
            "orders": orders,
            "history": history,
            "weights": weights,
        },
    )
    restore(cfg, base, out)
    print("sealed", level, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "vectors",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
