"""Check the training signal of a graph- and shape-dependent assignment margin."""

import argparse
from pathlib import Path

import numpy as np
import torch
from curve_assignment_loss import TIE, auxiliary, best, chamfer, costs, sample
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from train_curve_assignment import prepared, restore
from train_pair_readout import backbone
from train_panel_vectors import load, objective, topology
from train_receiver import pack

MODES = ("graph", "flat", "adaptive")
PAIRS = (("adaptive", "graph"), ("adaptive", "flat"), ("flat", "graph"))


def margins(d, plan):
    n, groups, maps, *_ = plan
    if d.shape != (n, n) or not np.isfinite(d).all() or np.min(d) < 0:
        raise ValueError("Target distances")
    allowed = np.zeros((n, n), dtype=bool)
    for i, src in enumerate(groups):
        for j in np.unique(maps[:, i]):
            allowed[np.ix_(src, groups[j])] = True
    if not allowed.diagonal().all():
        raise ValueError("Missing identity")
    nearest = np.stack([d[mask].min(axis=0) for mask in allowed])
    adaptive = np.where(nearest < 1e-8, 0.0, np.minimum(3.0, 0.25 * nearest))
    if adaptive[allowed].any():
        raise ValueError("Margin on compatible assignment")
    return {"graph": np.zeros_like(d), "flat": 3.0 * (~allowed), "adaptive": adaptive}


def penalty(x, y, c, good, margin):
    rows = np.arange(len(x))
    _, bad = linear_sum_assignment(c - margin)
    added = margin[rows, bad].sum()
    gap = (c[rows, good] - c[rows, bad]).sum() + added
    if gap < -TIE or margin[rows, good].any():
        raise ValueError("Invalid gap")
    if gap <= TIE:
        return x.sum() * 0, bad
    change = np.flatnonzero(good != bad)
    i = np.tile(change, 2)
    j = np.concatenate([good[change], bad[change]])
    better, worse = chamfer(x[i].double(), y[j].double()).chunk(2)
    loss = (better - worse).sum() + float(added)
    if not torch.isfinite(loss) or abs(loss.detach().item() - gap) > 1e-4 * len(change):
        raise ValueError("Cost mismatch")
    return (loss / len(x)).to(x.dtype), bad


def probe(net, row, counts, control, ref, plan):
    a, y, idx, k, c, r, target = pack([row])
    top = topology(counts, idx, len(a))
    output = net(a, idx, k, c, r, False, top)
    loss = objective(output, y, target, top[1])
    x = sample(output[0], top, *control)
    diag, old, _ = auxiliary(x, ref, [plan])
    base = loss[0] + 0.25 * loss[1:].sum() + 0.25 * diag / 120

    def direction(term):
        grad = torch.autograd.grad(
            base + term / 120, tuple(net.parameters()), retain_graph=True
        )
        flat = torch.cat([g.detach().double().flatten() for g in grad])
        norm = flat.norm()
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError("Invalid gradient")
        return flat / norm

    reference = direction(old)
    target = ref.detach().numpy()
    cost = costs(x.detach().numpy(), target)
    good = best(cost, plan)
    gradients = {}
    summary = {}
    for mode, margin in margins(costs(target, target), plan).items():
        term, bad = penalty(x, ref, cost, good, margin)
        gradients[mode] = direction(term)
        summary[mode] = {"penalty": term.detach().item(), "order": bad.tolist()}
    if abs(
        summary["graph"]["penalty"] - old.detach().item()
    ) > 1e-6 or not torch.allclose(reference, gradients["graph"], rtol=1e-5, atol=1e-8):
        raise ValueError("Graph reference changed")
    return {
        "panels": len(ref),
        "compatible": good.tolist(),
        "methods": summary,
        "cosines": {
            m + "_" + b: float((gradients[m] @ gradients[b]).clamp(-1, 1))
            for m, b in PAIRS
        },
    }


def aggregate(results):
    out = []
    for m, b in PAIRS:
        cs = [r["cosines"][m + "_" + b] for r in results]
        out.append(
            {
                "method": m,
                "control": b,
                "n": len(cs),
                "active": sum(r["methods"][m]["penalty"] > 0 for r in results),
                "control_active": sum(r["methods"][b]["penalty"] > 0 for r in results),
                "changed": sum(
                    r["methods"][m]["order"] != r["methods"][b]["order"]
                    for r in results
                ),
                "material": sum(c < 0.99 for c in cs),
                "min_cosine": min(cs),
            }
        )
    return out


def run(features, data, serial, plain, relations, receiver, vectors, root, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen, x, cfg = backbone(features, data, serial, plain, "train")
    base = vectors / "small"
    fit = receiver / "small"
    prior = root / "curve_assignment_v2/full"
    if not load(base, cfg, plain, relations, fit)[1]:
        raise ValueError("Cache")
    models, small = restore(cfg, vectors / "full", prior)
    if small:
        raise ValueError("Graph weights")
    model = models["graph"].eval()
    offsets, rows, counts, controls, targets, plans = prepared(
        frozen, x, cfg, data, plain, relations, fit, True
    )
    if len(rows) != 128 or len(offsets) != 129:
        raise ValueError("Training split")
    records = []
    for i, args in enumerate(zip(rows, counts, controls, targets, plans, strict=True)):
        records.append({"index": i, "start": int(offsets[i]), **probe(model, *args)})
    totals = aggregate(records)
    payload = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/orbit-margin.md")),
        "weights": digest(prior / "graph.pt"),
        "fit": digest(prior / "done.json"),
        "cache": digest(base / "done.json"),
        "paired": cfg["paired"],
        "records": records,
        "scores": totals,
        "advance": all(t["material"] >= 7 for t in totals[:2]),
    }
    out = root / "orbit_margin.json"
    if published:
        if read(out) != payload:
            raise ValueError("Changed probe")
    else:
        if out.exists():
            raise FileExistsError(out)
        record_json(out, payload)
    print(totals, payload["advance"], digest(out), flush=True)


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
    parser.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
