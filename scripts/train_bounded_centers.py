"""Matched curve fits with a fallback center on self-cancelling predicted contours."""

import argparse
from pathlib import Path

import numpy as np
import torch
from centroid_probe import aggregate, bound
from curve_assignment_loss import sample
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_curve_assignment import (
    MODES,
    SEED,
    Vectors,
    auxiliary,
    backbone,
    batches,
    load,
    objective,
    order_hash,
    pack,
    prepared,
    private,
    protocol,
    restore,
    topology,
)


def validate_probe(root):
    d = root / "centroid_probe"
    m = read(d / "protocol.json")
    p = read(d / "first.json")
    f = read(d / "all.json")
    if not (
        m["code"] == digest(Path(__file__).with_name("centroid_probe.py"))
        and m["plan"] == digest(Path("docs/centroid-control.md"))
        and m["helpers"] == signature(m["helpers"])
        and m["checkpoint"] == digest(root / "curve_assignment_v2/full/epoch_01.pt")
        and m["source"] == digest(root / "curve_assignment_v2/full/protocol.json")
        and p["source"] == f["source"] == digest(d / "protocol.json")
        and len(p["files"]) == 4
        and len(f["files"]) == 313
    ):
        raise ValueError("Unverified probe")
    rows = []
    ranks = []
    for j in range(1, 314):
        name = f"batch_{j:03d}.json"
        h = digest(d / name)
        z = read(d / name)
        if (
            h != f["files"][name]
            or (j <= 4 and p["files"][name] != h)
            or z["source"] != f["source"]
            or z["batch"] != j
            or len(z["ranks"]) not in (16, 32)
        ):
            raise ValueError("Probe batch mismatch")
        rows.append(z)
        ranks += z["ranks"]
    if (
        order_hash([np.asarray(z["ranks"]) - 1 for z in rows]) != m["order"]
        or sorted(ranks) != list(range(1, 10001))
        or aggregate(rows) != f["summary"]
        or aggregate(rows[:4]) != p["summary"]
        or any(r["panels"] != 109440 for r in f["summary"])
    ):
        raise ValueError("Incomplete probe")
    return f["summary"]


def manifest(root, cfg, base):
    return {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/bounded-centers.md")),
        "paired": cfg["paired"],
        "probe": digest(root / "centroid_probe/all.json"),
        "parent": protocol(cfg, base),
        "helpers": {
            **protocol(cfg, base)["helpers"],
            **signature(("train_curve_assignment", "centroid_probe")),
        },
    }


def restore_bounded(root, cfg, base, level):
    d = root / "bounded_centers" / level
    done = read(d / "done.json")
    if not (
        read(d / "protocol.json") == manifest(root, cfg, base)
        and done["source"] == digest(d / "protocol.json")
        and done["orders"] == read(base / "protocol.json")["orders"]
        and len(done["history"]) == len(done["orders"])
        and set(done["weights"]) == set(MODES)
    ):
        raise ValueError("Stale bounded fit")
    nets = {}
    for k in MODES:
        p = d / (k + ".pt")
        if digest(p) != done["weights"][k]:
            raise ValueError("Bounded model changed")
        net = Vectors()
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        nets[k] = net.eval()
    return nets


def run(features, data, serial, plain, relations, receiver, vectors, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    summary = validate_probe(root)
    if not any(20 * r["discordant"] >= r["n"] for r in summary):
        raise ValueError("Control did not qualify")
    frozen, x, cfg = backbone(features, data, serial, plain, "train")
    level = "small" if first else "full"
    base = vectors / level
    fit = receiver / level
    if load(base, cfg, plain, relations, fit)[1] != first:
        raise ValueError("Wrong parent")
    if first:
        original, small = restore(cfg, base, root / "curve_assignment_v2/small")
        if not small:
            raise ValueError("Wrong pilot")
    else:
        restore_bounded(root, cfg, vectors / "small", "small")
    orders = read(base / "protocol.json")["orders"]
    offsets, rows, counts, controls, targets, plans = prepared(
        frozen, x, cfg, data, plain, relations, fit, first
    )
    if len(rows) != (128 if first else 10000) or len(orders) != (2 if first else 18):
        raise ValueError("Split")
    out = root / "bounded_centers" / level
    out.mkdir(exist_ok=False, parents=True)
    record_json(out / "protocol.json", manifest(root, cfg, base))
    models = {}
    for key in (*MODES, "shape_replay", "graph_replay") if first else MODES:
        torch.manual_seed(SEED)
        net = Vectors()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        models[key] = (net, opt, sched)
    history = []
    for e, order in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != order:
            raise ValueError("Different schedule")
        total = {k: torch.zeros(6) for k in models}
        guarded = dict.fromkeys(MODES, 0)
        peaks = dict.fromkeys(MODES, 0.0)
        designs = panels = seams = active = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            top = topology([n for i in ids for n in counts[i]], idx, len(a))
            ref = torch.cat([targets[i] for i in ids])
            kind = torch.cat([controls[i][0] for i in ids])
            par = torch.cat([controls[i][1] for i in ids])
            books = [plans[i] for i in ids]
            designs += len(ids)
            panels += len(ref)
            seams += len(target)
            for key, (net, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                outp = net(a, idx, k, c, r, False, top)
                loss = objective(outp, y, target, top[1])
                obj = loss[0] + 0.25 * loss[1:].sum()
                if key in MODES:
                    raw, samples, mask, _ = bound(outp[0], top, kind, par)
                    if not torch.equal(
                        raw.detach(), sample(outp[0].detach(), top, kind, par)
                    ):
                        raise ValueError("Changed raw coordinates")
                    guarded[key] += int(mask.sum())
                    peaks[key] = max(peaks[key], samples.detach().abs().max().item())
                else:
                    samples = sample(outp[0], top, kind, par)
                diag, gap, num = auxiliary(
                    samples, ref, books if key.startswith("graph") else None
                )
                obj = obj + (0.25 * diag + gap) / 120
                if key == "graph":
                    active += num
                obj.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[key][:4] += loss.detach()
                total[key][4] += diag.detach()
                total[key][5] += gap.detach()
        if not (
            designs == len(rows)
            and panels == (1468 if first else 109440)
            and seams == (3971 if first else 301662)
            and active > 0
        ):
            raise ValueError("Lost data")
        for _, _, sched in models.values():
            sched.step()
        stats = {k: (v / len(chunks)).tolist() for k, v in total.items()}
        if first:
            prev = read(root / "curve_assignment_v2/small/done.json")["history"][e]
            if any(stats[k + "_replay"] != prev["loss"][k] for k in MODES):
                raise ValueError("Pilot loss mismatch")
        history.append(
            {
                "panels": panels,
                "seams": seams,
                "designs": designs,
                "active": active,
                "guarded": guarded,
                "peaks": peaks,
                "loss": stats,
            }
        )
        torch.save(
            {
                "history": history,
                "protocol": digest(out / "protocol.json"),
                "models": {
                    k: [a.state_dict() for a in items] for k, items in models.items()
                },
                "rng": torch.get_rng_state(),
            },
            out / f"epoch_{e + 1:02d}.pt",
        )
        print(
            e + 1,
            guarded,
            active,
            {k: round(v, 1) for k, v in peaks.items()},
            flush=True,
        )
    if first:
        if not sum(sum(r["guarded"].values()) for r in history):
            raise ValueError("No guarded pilot cases")
        for k in MODES:
            if not all(
                torch.equal(a, b)
                for a, b in zip(
                    models[k + "_replay"][0].parameters(),
                    original[k].parameters(),
                    strict=True,
                )
            ):
                raise ValueError("Control parameter drift")
    weights = {}
    for k in MODES:
        file = out / (k + ".pt")
        torch.save(models[k][0].state_dict(), file)
        weights[k] = digest(file)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "history": history,
            "orders": orders,
            "weights": weights,
        },
    )
    restore_bounded(root, cfg, base, level)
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
