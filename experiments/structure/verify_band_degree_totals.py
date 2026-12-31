"""Recompute all orderings, then check saved proposals without rerunning integer search."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_band_degree_totals as grade

pred = grade.pred
base = pred.base
store = pred.store


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.FIT
    )
    keys, vocab, y, _ = base.fit.reg.train_rows(data, paired, {"paired": h}, 10000)
    s = pred.dec.Search(keys, vocab)
    raw, z = scores["height"]
    z = z.astype(float)
    labels, mass = pred.degrees_and_mass(s, y.numpy(), z)
    rec = read(root / base.fit.STUDY / "all/done.json")
    choices, sizes = pred.rank(labels, mass, np.asarray(rec["bands"])[s.panels])
    cfg = read(root / pred.STUDY / "protocol.json")
    if not (
        cfg["sizes"] == sizes
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["paired"] == h == digest(paired / "paired.json")
    ):
        raise ValueError("Prediction identity")
    files = store.old.bind(root / pred.STUDY, grade.SOURCES[pred.STUDY])
    old = store.old.bind(root / base.STUDY, pred.CONTROL)
    distinct = 0
    failures = 0
    for j in range(500):
        i = j + 1
        p = store.old.checked(root / pred.STUDY, files, i)
        a = store.old.checked(root / base.STUDY, old, i)["plans"]["height"]
        if p["input"][base.STUDY] != old[f"case_{i:03d}.json"] or p[
            "initial"
        ] != pred.counts(a):
            raise ValueError("Wrong baseline")
        pred.dec.check(s, m["bank"], a, raw[j], z[j])
        known = {tuple(p["initial"]): "height"}
        for k in pred.ARMS:
            if p["orders"][k] != choices[k][j]:
                raise ValueError("Forecast drift")
            q = p["proposals"][k]
            key = tuple(p["orders"][k][0])
            if key in known:
                if q != {"reuse": known[key]}:
                    raise ValueError("Reuse mismatch")
                continue
            known[key] = k
            v, e = grade.resolve(p, a, k)
            if e:
                failures += 1
                continue
            pred.dec.check(s, m["bank"], v, raw[j], z[j])
            if tuple(pred.counts(v)) != key or v["regret"] + 1e-5 < a["regret"]:
                raise ValueError("Count or objective drift")
            distinct += 1
    print(
        "500 rows verified",
        distinct,
        "new layouts",
        failures,
        "failed searches",
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
