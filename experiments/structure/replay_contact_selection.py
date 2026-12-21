"""S37 repeat with deterministic sums and canonical ties, without reference access."""

import argparse
import math
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import compact, digest, read, record_json

from experiments.structure import select_contact_graph as s

STUDY = s.STUDY + "/canonical"


def score(obj, fit, i):
    cols, values = fit
    contributions = [[], [], []]
    for tag, key, value in s.tokens(*s.x.unpack(obj)):

        def lookup(v, key=key, tag=tag):
            j = cols.get((tag, key, v))
            return 0.0 if j is None else float(values[j, i])

        contributions[tag].extend([lookup(None), lookup(value), -1.0])
    return [round(math.fsum(sorted(vals)), 12) for vals in contributions]


def predict(new, old, fit, i):
    pool = old["original"] + [new["graphs"][j] for j in new["extra"]["star"]]
    text = [compact(v) for v in pool]
    if len(set(text)) != len(text) or len(pool) > s.graphs.BUDGET:
        raise ValueError("Invalid proposals")
    scores = {
        key: list(v)
        for key, v in zip(
            s.TASKS,
            zip(*(score(obj, fit, i) for obj in pool), strict=True),
            strict=True,
        )
    }
    scores["shift"] = [score(obj, fit, (i + 1) % fit[1].shape[1])[2] for obj in pool]
    scores["original"] = scores["star"][: len(old["original"])]
    ranks = {
        m: sorted(range(len(v)), key=lambda j, v=v: (-v[j], text[j]))
        for m, v in scores.items()
    }
    return {"scores": scores, "ranks": ranks}


def protocol(paired, features):
    return {"code": digest(Path(__file__)), "base": s.protocol(paired, features)}


def run(features, root, paired, tower, cells, published):
    private(root)
    a = s.graphs.verify(root / s.model.STUDY, s.stage.DRAW)
    b = s.graphs.verify(root / s.graphs.STUDY, s.model.prior.DRAW)
    for src, stamp in ((a, s.model.protocol(paired)), (b, s.graphs.protocol(paired))):
        if read(src[0] / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, features)
    if not published:
        predict(
            checked(*a, 1),
            checked(*b, 1),
            s.fit(features, paired, tower, cells, 128),
            0,
        )
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    fitted = s.fit(features, paired, tower, cells, 10000)
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if published:
            s.base.check(out, part)
        if part == "all":
            s.base.check(out, "first")
        files = {}
        for i in ids:
            new, old = checked(*a, i), checked(*b, i)
            key = f"case_{i:03d}.json"
            if new["input"] != b[1][key]:
                raise ValueError("Source drift")
            obj = {
                "rank": i,
                "input": [a[1][key], b[1][key]],
                "source": digest(out / "protocol.json"),
                **predict(new, old, fitted, i - 1),
            }
            if published or (part == "all" and i in PILOT):
                if read(out / key) != obj:
                    raise ValueError("Changed predictions")
            else:
                record_json(out / key, obj)
            files[key] = digest(out / key)
        if not published:
            finish(out, part, files)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
