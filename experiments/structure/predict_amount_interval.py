"""Freeze interpolated requests on the previously generated actions without references."""

import argparse
import math
from pathlib import Path

import torch

from experiments.structure import fit_amount_interval as fit

source = fit.source
model = source.model.model
old = fit.old
STUDY = "predict_amount_interval"
ARCHIVES = {
    "draw": model.ARCHIVES["draw"],
    "conditional_image_amount/full": "c619d162497a36aaf9a5847b0b5c2a9a06dd97272fe40e21db86bf5e81bf6542",
    "conditional_cells/full": "eda1ea3ba0420670632865c89ceea22b860e8af309e98fd9b94e42961afd3444",
}
ARMS = ("original", "uniform", *fit.WIDTH)


def predict(models, raw, pr, cr):
    a, b = pr["pred"], cr["pred"]
    source.cells.same(a, b)
    item = raw["drawings"][raw["owners"]["joint"]]
    before = item["free"]["before"]
    rules = item["entries"]["separate"]["rules"]
    if [j for j, r in enumerate(rules) if r] != [q["stitch"] for q in a]:
        raise ValueError("Lost a predicted gather")
    if not a:
        return []
    inputs = []
    for t, c in zip(a, b, strict=True):
        j = t["stitch"]
        d = t["side"]
        p = t["values"]
        if rules[j] != ["gather", d, p["original"]]:
            raise ValueError("Command mismatch")
        values = [p[k] for k in ("original", "fixed", "lookup", "geometry")] + [
            c["values"]["image"],
            p["image"],
        ]
        inputs.append(source.features(values, before[j][d], before[j][1 - d], t["n"]))
    x = torch.tensor(inputs, dtype=torch.float64)
    values = {
        "original": x[:, 0],
        "uniform": x[:, :6].mean(1),
        **{k: m(x) for k, m in models.items()},
    }
    result = []
    for i, t in enumerate(a):
        out = {}
        for k in ARMS:
            val = float(values[k][i])
            row = inputs[i][: fit.WIDTH.get(k, 6)]
            lo, hi = min(row), max(row)
            if not math.isfinite(val) or not lo - 1e-12 <= val <= hi + 1e-12:
                raise ValueError("Extrapolation")
            out[k] = min(hi, max(val, lo))
        result.append({"stitch": t["stitch"], "side": t["side"], "values": out})
    return result


@torch.no_grad()
def run(root, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    heads = fit.load(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(source.SPEC),
        "archive": ARCHIVES,
        "fit": old.digest(root / fit.STUDY / "full/done.json"),
        "helpers": [
            old.digest(Path(m.__file__))
            for m in (model, old, fit, source, source.cells)
        ],
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            raw, pr, cr = [old.checked(p, idx, i) for p, idx in arc]
            if pr["input"] != cr["input"] or pr["input"] != [raw["input"], sig[0]]:
                raise ValueError("Address provenance")
            rows.append({"rank": i, "input": sig, "pred": predict(heads, raw, pr, cr)})
        if n == 500 and sum(len(r["pred"]) for r in rows) != 2477:
            raise ValueError("Wrong total")
        model.save(out, part, rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
