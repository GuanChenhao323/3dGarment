"""Training-only influence decomposition and held-contour chord corrections."""

import argparse
import hashlib
from pathlib import Path

import torch
from check_plan_evidence import render
from predict_stitch_program import digest, read, record_json

from experiments.structure import audit_exposed_fit as audit

trainer = audit.trainer
STUDY = "chord_influence"


def fold(key):
    return int.from_bytes(hashlib.sha256(repr(key).encode("ascii")).digest(), "big") % 5


def objective(x, y, w):
    r = (y - x @ w).norm(dim=1)
    return torch.where(r <= 10, r.square(), 20 * r - 100).sum() + 10 * w.square().sum()


def robust(x, y, start):
    w = start
    for _ in range(8):
        scale = (10 / (y - x @ w).norm(dim=1, keepdim=True).clamp_min(10)).sqrt()
        new = trainer.solve(x * scale, y * scale)
        if objective(x, y, new) > objective(x, y, w) + 1e-6:
            raise ValueError("Huber loss increased")
        w = new
    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite fit")
    return w


def breakdown(context, x, y, w):
    base = y.norm(dim=1)
    pred = x @ w
    for label, correction in [("raw", pred), ("cap", trainer.correction(x, w))]:
        dist = (y - correction).norm(dim=1)
        for band, mask in [
            ("small", base <= 10),
            ("middle", (base > 10) & (base <= 50)),
            ("large", base > 50),
        ]:
            a, b = base[mask], dist[mask]
            yield {
                "context": context,
                "stage": label,
                "band": band,
                "ports": len(a),
                "wins": int((b < a).sum()),
                "losses": int((b > a).sum()),
                "over_cap": int((pred[mask].norm(dim=1) > 10).sum()),
                "delta_um": round(1000 * float((b - a).sum())),
                "delta_mm2": round(float((b.square() - a.square()).sum())),
            }


def predict(data, folds):
    target, y = data["exposed"]
    errors = {"original": y.norm(dim=1)}
    for k, (x, t) in data.items():
        for j in range(5):
            hold = folds == j
            if not hold.any() or hold.all():
                raise ValueError("Empty partition")
            train = x[~hold], t[~hold]
            w = trainer.solve(*train)
            for method, model in [("ridge", w), ("huber", robust(*train, w))]:
                name = method + "_" + k
                if name not in errors:
                    errors[name] = torch.full_like(errors["original"], float("nan"))
                errors[name][hold] = (
                    y[hold] - trainer.correction(target[hold], model)
                ).norm(dim=1)
    if any(not torch.isfinite(e).all() for e in errors.values()):
        raise ValueError("Unscored ports")
    return errors


def summarize(errors, sizes):
    stats = {}
    result = []
    baseline = torch.stack([r.mean() for r in errors["original"].split(sizes)])
    for arm, e in errors.items():
        avg = torch.stack([r.mean() for r in e.split(sizes)])
        m = torch.stack([e.mean(), avg.mean(), e.square().mean().sqrt()])
        stats[arm] = m
        a, b, c = [round(1000 * float(v)) for v in m]
        result.append(
            {
                "arm": arm,
                "n": len(avg),
                "ports": len(e),
                "mean_um": a,
                "garment_um": b,
                "rms_um": c,
                "helped": int((avg < baseline).sum()),
                "hurt": int((avg > baseline).sum()),
            }
        )
    wins = {
        k: int((stats["huber_exposed"] < stats[k]).all())
        for k in ("original", "ridge_exposed", "huber_teacher")
    }
    row = next(r for r in result if r["arm"] == "huber_exposed")
    wins["majority"] = int(row["helped"] > row["hurt"])
    return result, [{**wins, "advance": int(all(wins.values()))}]


def tables(samples, keys, weights):
    data = {
        k: tuple(torch.cat(t) for t in zip(*(r[k] for r in samples), strict=True))
        for k in trainer.ARMS
    }
    influence = [r for k, w in weights.items() for r in breakdown(k, *data[k], w)]
    sizes = [len(s["exposed"][0]) for s in samples]
    idx = [fold(k) for k in keys]
    folds = torch.repeat_interleave(torch.tensor(idx), torch.tensor(sizes))
    scores, gate = summarize(predict(data, folds), sizes)
    split = [
        {
            "fold": j,
            "n": idx.count(j),
            "contours": len({k for k in keys if fold(k) == j}),
            "ports": int((folds == j).sum()),
        }
        for j in range(5)
    ]
    return {
        "chord_influence": influence,
        "chord_folds": split,
        "chord_holdout": scores,
        "chord_screen": gate,
    }


@torch.no_grad()
def run(features, data, serial, plain, relations, prior, root, receipt, published):
    samples, keys, ranks, weights = audit.replay(
        features, data, serial, plain, relations, prior, root, receipt
    )
    reports = tables(samples, keys, weights)
    d = root / STUDY / "all"
    if not published:
        d.mkdir(parents=True, exist_ok=True)
    splits = [{"rank": r, "fold": fold(k)} for r, k in zip(ranks, keys, strict=True)]
    f = d / "split.json"
    if not published and not f.exists():
        record_json(f, splits)
    if read(f) != splits:
        raise ValueError("Split drift")
    files = {f.name: digest(f)}
    for k, rows in reports.items():
        f = d / (k + ".csv")
        buf = render(rows)
        if not published and not f.exists():
            f.write_bytes(buf)
        if f.read_bytes() != buf or (
            published and Path("reports", f.name).read_bytes() != buf
        ):
            raise ValueError("Table drift")
        files[f.name] = digest(f)
    info = {
        "fit": receipt,
        "files": files,
        "code": [
            digest(Path(p))
            for p in (__file__, audit.__file__, "docs/chord-influence.md")
        ],
    }
    f = d / "done.json"
    if not published and not f.exists():
        record_json(f, info)
    if read(f) != info:
        raise ValueError("Receipt drift")
    print(digest(f), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "prior", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
