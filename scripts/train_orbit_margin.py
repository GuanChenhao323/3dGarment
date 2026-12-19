"""Train two margin variants on the unchanged Graph schedule."""

import argparse
from pathlib import Path

import numpy as np
import torch
from curve_assignment_loss import TIE, best, chamfer, costs
from orbit_margin import margins
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from train_curve_assignment import (
    SEED,
    Vectors,
    backbone,
    batches,
    load,
    objective,
    order_hash,
    pack,
    prepared,
    protocol,
    restore,
    sample,
    topology,
)

ARMS = ("flat", "adaptive")


def terms(x, y, plans, matrices):
    diag = chamfer(x.double(), y.double()).mean().to(x.dtype)
    start = active = 0
    total = offset = 0.0
    a, b = [], []
    xn, yn = x.detach().numpy(), y.detach().numpy()
    for p, m in zip(plans, matrices, strict=True):
        n = p[0]
        ix = np.arange(n)
        c = costs(xn[start : start + n], yn[start : start + n])
        good = best(c, p)
        _, bad = linear_sum_assignment(c - m)
        extra = m[ix, bad].sum()
        gap = (c[ix, good] - c[ix, bad]).sum() + extra
        if gap < -TIE or m[ix, good].any():
            raise ValueError("Incompatible margin")
        if gap > TIE:
            changed = np.flatnonzero(good != bad)
            a.extend(zip(start + changed, start + good[changed], strict=True))
            b.extend(zip(start + changed, start + bad[changed], strict=True))
            active += 1
            offset += extra
            total += gap
        start += n
    if start != len(x) or x.shape != y.shape:
        raise ValueError("Panel count")
    if not a:
        return diag, diag * 0, 0
    u, v = torch.as_tensor(np.array(a + b)).T
    src, dst = chamfer(x[u].double(), y[v].double()).chunk(2)
    loss = (src - dst).sum() + float(offset)
    if not torch.isfinite(loss) or abs(loss.detach().item() - total) > 1e-4 * len(a):
        raise ValueError("Inconsistent assignment distance")
    return diag, (loss / len(x)).to(x.dtype), active


def stamp(root, level, cfg, base):
    return {
        "code": digest(Path(__file__)),
        "margin": digest(Path("scripts/orbit_margin.py")),
        "plan": digest(Path("docs/orbit-training.md")),
        "screen": digest(root / "orbit_margin.json"),
        "definition": digest(Path("docs/orbit-margin.md")),
        "baseline": digest(root / "curve_assignment_v2" / level / "done.json"),
        "protocol": protocol(cfg, base),
        "arms": list(ARMS),
    }


def reload_heads(root, level, cfg, base):
    folder = root / "orbit_fit" / level
    meta = read(folder / "done.json")
    if (
        meta["source"] != digest(folder / "protocol.json")
        or read(folder / "protocol.json") != stamp(root, level, cfg, base)
        or meta["orders"] != read(base / "protocol.json")["orders"]
        or len(meta["history"]) != len(meta["orders"])
    ):
        raise ValueError("Stale fit")
    out = {}
    for name in ARMS:
        f = folder / (name + ".pt")
        if digest(f) != meta["weights"][name]:
            raise ValueError("Stale head")
        net = Vectors()
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        out[name] = net.eval()
    return out


def run(features, data, serial, plain, relations, receiver, vectors, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    level = "small" if first else "full"
    base = vectors / level
    fit = receiver / level
    prior = root / "curve_assignment_v2" / level
    old, pilot = restore(cfg, base, prior)
    if pilot != first or load(base, cfg, plain, relations, fit)[1] != first:
        raise ValueError("Wrong base")
    screen = read(root / "orbit_margin.json")
    if (
        not screen["advance"]
        or screen["code"] != digest(Path("scripts/orbit_margin.py"))
        or screen["plan"] != digest(Path("docs/orbit-margin.md"))
        or screen["fit"] != digest(root / "curve_assignment_v2/full/done.json")
    ):
        raise ValueError("Missing screen")
    out = root / "orbit_fit" / level
    if not first:
        reload_heads(root, "small", cfg, vectors / "small")
    offsets, rows, counts, controls, targets, plans = prepared(
        net, x, cfg, data, plain, relations, fit, first
    )
    orders = read(base / "protocol.json")["orders"]
    if len(rows) != (128 if first else 10000) or len(orders) != (2 if first else 18):
        raise ValueError("Training split")
    matrices = [
        margins(costs(y.numpy(), y.numpy()), p)
        for y, p in zip(targets, plans, strict=True)
    ]
    models = {}
    for m in ("graph", *ARMS) if first else ARMS:
        torch.manual_seed(SEED)
        model = Vectors()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        models[m] = (
            model,
            opt,
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, len(orders), eta_min=0.0003
            ),
        )
    history = []
    out.mkdir(parents=True, exist_ok=False)
    record_json(out / "protocol.json", stamp(root, level, cfg, base))
    for e, h in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != h:
            raise ValueError("Batch drift")
        totals = {m: torch.zeros(6) for m in models}
        active = dict.fromkeys(models, 0)
        n = panels = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            top = topology([n for i in ids for n in counts[i]], idx, len(a))
            ref = torch.cat([targets[i] for i in ids])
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
                samples = sample(output[0], top, kind, params)
                diag, excess, num = terms(
                    samples, ref, programs, [matrices[i][m] for i in ids]
                )
                active[m] += num
                obj = obj + (0.25 * diag + excess) / 120
                obj.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                totals[m][:4] += loss.detach()
                totals[m][4] += diag.detach()
                totals[m][5] += excess.detach()
        if (
            n != (3971 if first else 301662)
            or panels != (1468 if first else 109440)
            or not min(active.values())
        ):
            raise ValueError("Training counts")
        for _, _, sched in models.values():
            sched.step()
        summary = {m: (v / len(chunks)).tolist() for m, v in totals.items()}
        if (
            first
            and summary["graph"]
            != read(prior / "done.json")["history"][e]["loss"]["graph"]
        ):
            raise ValueError("Graph history")
        history.append(
            {"seams": n, "panels": panels, "active": active, "loss": summary}
        )
        torch.save(
            {
                "epoch": e + 1,
                "history": history,
                "source": digest(out / "protocol.json"),
                "models": {
                    m: [part.state_dict() for part in parts]
                    for m, parts in models.items()
                },
                "rng": torch.get_rng_state(),
            },
            out / f"epoch_{e + 1:02d}.pt",
        )
        print(e + 1, active, flush=True)
    if first and any(
        not torch.equal(u, v)
        for u, v in zip(
            old["graph"].parameters(), models["graph"][0].parameters(), strict=True
        )
    ):
        raise ValueError("Graph weights")
    weights = {}
    for m in ARMS:
        f = out / (m + ".pt")
        torch.save(models[m][0].state_dict(), f)
        weights[m] = digest(f)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "history": history,
            "orders": orders,
            "weights": weights,
        },
    )
    reload_heads(root, level, cfg, base)
    print(level, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "vectors",
        "root",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
