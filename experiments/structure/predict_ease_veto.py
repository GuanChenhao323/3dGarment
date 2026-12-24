"""Reopen the Interval predictions masked by Separate gather decisions."""

import argparse
import random
from pathlib import Path

import torch
from draw_interval_program import readouts as intervals
from draw_signed_feed import readouts
from train_interval_program import load

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model

STUDY = "predict_ease_veto"
SPEC = Path("docs/ease-veto.md")
FIT = "bba0f0b0ddc8002b09a2a6a2332a5f530621deb8ac70ef03210e6a8ac1cbec1b"
ARCHIVES = {
    "plans": model.ARCHIVES["plans"],
    "draw": model.ARCHIVES["draw"],
    "joint_ease": model.match.ARCHIVES["joint_ease"],
}
ARMS = ("keep", "ease", "weak", "random")


def attach(base, pred):
    return [
        r or (e if e and e[0] == "ease" else 0) for r, e in zip(base, pred, strict=True)
    ]


def select(i, base, probs, pred):
    if not len(base) == len(probs) == len(pred) or any(
        c and c[0] != "gather" for c in base
    ):
        raise ValueError("Bad predictions")
    options = [j for j, x in enumerate(base) if x]
    remove = [j for j in options if pred[j] and pred[j][0] == "ease"]
    n = len(remove)
    weak = sorted(options, key=lambda j: (probs[j][1 + base[j][1]], j))[:n]
    blind = random.Random(1212 + i).sample(options, n)
    return {"keep": [], "ease": remove, "weak": sorted(weak), "random": sorted(blind)}


def commands(r, k):
    drop = set(r["remove"][k])
    base = [0 if j in drop else a for j, a in enumerate(r["base"])]
    return base, attach(base, r["interval"])


def predict(ctx, reader, i, t, item, prior):
    net, x, cls, _, _, models = ctx
    img = x[i - 1 : i]
    base, probs, _ = readouts(net, img, t, cls, {"separate": models["separate"]})[
        "separate"
    ]
    pred, scores = intervals(net, img, t, cls, reader)["interval"]
    if (
        base != item["rules"]
        or base != prior["separate"]
        or attach(base, pred) != prior["interval"]
    ):
        raise ValueError("Original predictions changed")
    selections = select(i, base, probs, pred)
    return {
        "base": base,
        "probs": probs,
        "interval": pred,
        "posterior": scores,
        "remove": selections,
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Incomplete ranks")
    out = []
    for k in ARMS:
        a = [set(r["remove"][k]) for r in rows]
        b = [set(r["remove"]["ease"]) for r in rows]
        if k != "keep" and any(len(u) != len(v) for u, v in zip(a, b, strict=True)):
            raise ValueError("Changed budget")
        out.append(
            {
                "arm": k,
                "n": len(rows),
                "gathers": sum(sum(bool(c) for c in r["base"]) for r in rows),
                "images": sum(bool(x) for x in a),
                "removed": sum(map(len, a)),
                "shared_ease": sum(len(u & v) for u, v in zip(a, b, strict=True)),
                "different_images": sum(u != v for u, v in zip(a, b, strict=True)),
            }
        )
    return {"ease_veto_selection.csv": out}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    interval,
    root,
    paired,
    published,
):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    weights = [
        old.digest(p / "done.json") for p in (plain, relations, fit, prior, trained)
    ]
    if (
        weights != old.read(root / "draw/protocol.json")["weights"]
        or old.digest(interval / "done.json") != FIT
        or old.read(root / "joint_ease/protocol.json")["fit"][:3] != weights[:2] + [FIT]
    ):
        raise ValueError("Changed fit")
    ctx = model.context(
        features, data, serial, plain, relations, fit, prior, trained, paired
    )
    reader = {
        "interval": load(interval, old.read(plain / "protocol.json"), plain, relations)[
            "interval"
        ]
    }
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "interval": FIT,
        "paired": old.digest(paired / "paired.json"),
        "helpers": model.signature(
            (
                "draw_interval_program",
                "train_interval_program",
                "train_signed_feed",
                "draw_signed_feed",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            a, b, c = [old.checked(p, idx, i) for p, idx in arc]
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            if c["input"] != sig[:2] or b["input"] != sig[0]:
                raise ValueError("Mismatched inputs")
            item = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
            z = predict(
                ctx, reader, i, a["plans"]["joint"]["actions"], item, c["policies"]
            )
            rows.append({"rank": i, "input": sig, **z})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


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
        "trained",
        "interval",
        "root",
        "paired",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
