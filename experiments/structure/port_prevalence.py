"""Separate mean training similarity from the frozen image-dependent graph scores."""

import argparse
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import port_neighborhood as src

base = src.base
STUDY = src.STUDY + "_prior"
SPEC = Path("docs/port-prevalence.md")
PRED = "93226bd1446d7f88a73a69bcb0503faf6839b9935e89ce39306910a7d251c0c2"
ARMS = ("prior", "residual", "shift_residual")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "old": src.protocol(features, paired),
        "inputs": PRED,
    }


def scores(item, table):
    g = src.src.src.cert.graph(item["plan"])
    mean = src.evaluate(g, *table, 0)["neighborhood"]
    return {
        "prior": mean,
        "residual": item["scores"]["neighborhood"] - mean,
        "shift_residual": item["scores"]["shift"] - mean,
    }


def pick(v, old, k):
    j = src.choose(v, k)
    if v[j]["score"] == v[old]["score"] and v[j]["scores"][k] == v[old]["scores"][k]:
        return old
    return j


def rows(features, root, paired, ids):
    folder, files = src.archive(root, src.STUDY, src.protocol(features, paired), PRED)
    raw, _ = src.model.train(paired, 10000)
    table = src.fit(raw, np.full((1, 10000), 1 / 10000))
    for i in ids:
        a = checked(folder, files, i)
        items = a["items"]
        if a["picked"] != {k: pick(items, a["old"], k) for k in src.ARMS}:
            raise ValueError("Changed S74 choice")
        v = [{"scores": scores(t, table), "score": t["score"]} for t in items]
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "priors": [r["scores"]["prior"] for r in v],
            "picked": {k: pick(v, a["old"], k) for k in ARMS},
        }


def run(features, root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first and not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    ids = PILOT if first else range(1, 501)
    files = {}
    for i, r in zip(ids, rows(features, root, paired, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        obj = {**r, "source": digest(out / "protocol.json")}
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Different choice")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
