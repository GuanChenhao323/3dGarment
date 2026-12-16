"""Replay the failed fp32 Graph fit only through the first failed cost check."""

import argparse
from pathlib import Path

import numpy as np
import torch
from curve_assignment_loss import auxiliary, chamfer, profile, sample, select
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_anonymous import SEED, batches
from train_curve_assignment import prepared
from train_pair_readout import backbone
from train_panel_vectors import Vectors, load, objective, topology
from train_receiver import pack
from train_remaining_counts import order_hash

# First four training-only lines saved before the failure under 037bf3be.
TRACE = [
    (5490, 23.594038, 0.333600),
    (5507, 19.585077, 0.280446),
    (5477, 19.182741, 0.278880),
    (5483, 19.238085, 0.265111),
]


def old_costs(x, y, plans):
    diag = chamfer(x, y).mean()
    good, bad, active, total = select(x.detach().numpy(), y.detach().numpy(), plans)
    if not good:
        return diag, diag * 0, active, None
    i, j = torch.as_tensor(np.array(good + bad)).T
    c, d = chamfer(x[i], y[j]).double().chunk(2)
    excess = (c - d).sum()
    info = None
    if abs(excess.detach().item() - total) > 1e-4 * len(good):
        with torch.no_grad():
            a, b = chamfer(x[i].double(), y[j].double()).chunk(2)
            err = (c - d) - (a - b)
            if abs((a - b).sum().item() - total) > 1e-4 * len(good):
                raise ValueError("Double precision also fails")
            auxiliary(x, y, plans)
            panel = int(i[err.abs().argmax()])
            info = {
                "assignment": float(total),
                "single": excess.item(),
                "double": (a - b).sum().item(),
                "limit": 1e-4 * len(good),
                "max_panel_error": err.abs().max().item(),
                "panel": panel,
                "peak_mm": x[panel].abs().max().item(),
                "target_peak_mm": y.abs().max().item(),
            }
    return diag, (excess / len(x)).to(x.dtype), active, info


def details(xy, top, kind, params, idx):
    with torch.no_grad():
        pts = profile(xy.double(), top[1], kind, params.double())[
            top[0] == idx
        ].flatten(0, 1)
        pts = pts - pts.mean(0)
        u, v = pts.T
        cross = u * v.roll(-1) - v * u.roll(-1)
        return {
            "area_mm2": abs(float(cross.sum())) / 2,
            "absolute_fan_mm2": float(cross.abs().sum()) / 2,
            "max_span_mm": float((pts.amax(0) - pts.amin(0)).max()),
        }


def run(features, data, serial, plain, relations, receiver, vectors, root):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    base = vectors / "full"
    fit = receiver / "full"
    if load(base, cfg, plain, relations, fit)[1]:
        raise ValueError("Full model required")
    old = root / "curve_assignment/full/protocol.json"
    meta = read(old)
    if (
        meta["base"] != digest(base / "done.json")
        or meta["paired"] != cfg["paired"]
        or meta["seed"] != SEED
    ):
        raise ValueError("Wrong previous fit")
    offsets, rows, counts, controls, targets, plans = prepared(
        net, x, cfg, data, plain, relations, fit, False
    )
    torch.manual_seed(SEED)
    model = Vectors()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 18, eta_min=0.0003)
    for epoch in range(5):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != cfg["orders"][epoch]:
            raise ValueError("Changed order")
        total = torch.zeros(2)
        active = 0
        for step, ids in enumerate(chunks):
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            top = topology([n for i in ids for n in counts[i]], idx, len(a))
            ref = torch.cat([targets[i] for i in ids])
            kind = torch.cat([controls[i][0] for i in ids])
            params = torch.cat([controls[i][1] for i in ids])
            programs = [plans[i] for i in ids]
            opt.zero_grad(set_to_none=True)
            output = model(a, idx, k, c, r, False, top)
            loss = objective(output, y, target, top[1])
            obj = loss[0] + 0.25 * loss[1:].sum()
            xy = sample(output[0], top, kind, params)
            diag, excess, num, issue = old_costs(xy, ref, programs)
            if issue:
                if epoch != 4:
                    raise ValueError("Unexpected failure epoch")
                panel = issue.pop("panel")
                issue.update(details(output[0], top, kind, params, panel))
                bounds = np.cumsum([len(counts[i]) for i in ids])
                garment = int(np.searchsorted(bounds, panel, side="right"))
                record_json(
                    root / "curve_precision.json",
                    {
                        "old": digest(old),
                        "code": digest(Path(__file__)),
                        "helpers": signature(
                            ("curve_assignment_loss", "train_curve_assignment")
                        ),
                        "epoch": epoch + 1,
                        "step": step + 1,
                        "rank": int(ids[garment]) + 1,
                        "panel_index": int(
                            panel - (bounds[garment - 1] if garment else 0)
                        ),
                        "stats": issue,
                    },
                )
                print("confirmed", epoch + 1, step + 1, issue, flush=True)
                return
            active += num
            obj = obj + (0.25 * diag + excess) / 120
            obj.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += torch.stack([diag.detach(), excess.detach()])
        sched.step()
        actual = (active, *(round(v, 6) for v in (total / len(chunks)).tolist()))
        if epoch >= len(TRACE) or actual != TRACE[epoch]:
            raise ValueError(f"Cannot reproduce old trace {epoch + 1} {actual}")
        print("replayed", epoch + 1, actual, flush=True)
    raise ValueError("No fifth-epoch failure")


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
    run(**vars(p.parse_args()))
