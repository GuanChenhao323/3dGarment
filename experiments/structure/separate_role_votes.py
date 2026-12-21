"""Choose the role before comparing numerical support in fixed S42 neighborhoods."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_realized_graphs import named
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import solve_visual_seam_votes as prior
from sewable.gen.stitch_program import compact

s = prior.model
base = s.base
fit = s.fit
STUDY = "separate_role_votes"
SPEC = Path("docs/separate-role-votes.md")
ARMS = ("separate", "locked")
METHODS = tuple(a if b == "pooled" else a + "_" + b for a in ARMS for b in s.METHODS)


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "base": s.protocol(features, paired),
        "predictions": prior.PRED,
    }


def choose(table, ctx, sim, original, limit=s.LIMIT):
    actions, freq, ids, contexts, labels, (lo, hi) = table
    if len(actions) == 1:
        sole = actions[0]
        return sole, sole, sole if original[0] == sole[0] else original
    weight = np.array(
        [4 ** sum(a == b for a, b in zip(row, ctx, strict=True)) for row in contexts],
        dtype=np.int64,
    )[labels]
    if sim is not None:
        designs = np.unique(ids)
        if len(designs) > limit:
            top = designs[np.argsort(-sim[designs], kind="stable")[:limit]]
            allow = np.zeros(len(sim), bool)
            allow[top] = True
            weight = weight * allow[ids]
    roles = np.fromiter((a[0] for a in actions), dtype=int)
    if not np.all(hi > lo) or np.any(roles[lo] != roles[hi - 1]):
        raise ValueError("Training role is not unique")
    counts = np.zeros(5, np.int64)
    np.add.at(counts, roles[lo], weight)
    changes = np.zeros(len(actions) + 1, np.int64)
    np.add.at(changes, lo, weight)
    np.add.at(changes, hi, -weight)
    scores = np.cumsum(changes[:-1])

    def best(mask):
        tie = np.flatnonzero(mask & (scores == scores[mask].max()))
        return actions[tie[np.argmax(freq[tie])]]

    released = best(roles == counts.argmax())
    locked = best(roles == original[0]) if counts[original[0]] else original
    return best(roles >= 0), released, locked


def predict(plan, model, i, previous):
    bank, images, _ = model
    orig = plan["source"]["operations"]
    result = {m: [] for m in METHODS}
    for j, ((exact, pooled, ctx), op) in enumerate(
        zip(s.keys(named(plan["source"])[1]), orig, strict=True)
    ):
        for method in s.METHODS:
            shift = (i + int(method == "shift")) % len(images)
            sim = None if method == "frequency" else images[shift]
            table = bank[exact if method == "exact" else pooled]
            baseline, a, b = choose(table, ctx, sim, s.encode(op))
            if (
                s.image.emit(*baseline, 0) != previous[method][j]
                or b[0] != s.encode(op)[0]
            ):
                raise ValueError("Old prediction or locked command changed")
            for name, value in zip(ARMS, (a, b), strict=True):
                key = name if method == "pooled" else name + "_" + method
                result[key].append(s.image.emit(*value, 0))
    return result


def run(features, data, root, paired, tower, cells, published):
    private(root)
    src = s.inputs(root, paired)
    old = prior.verify(root / s.STUDY, prior.PRED)
    if read(old[0] / "protocol.json") != s.protocol(features, paired):
        raise ValueError("Source drift")
    stamp = protocol(features, paired)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    if not published:
        fit(features, data, paired, root, tower, cells, 128)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    model = fit(features, data, paired, root, tower, cells, 10000)
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in ids:
            key = f"case_{i:03d}.json"
            plan = checked(*src, i)["plans"]["coupled"]
            prev = checked(*old, i)
            if prev["input"] != src[1][key]:
                raise ValueError("Unpaired plan")
            obj = json.loads(
                compact(
                    {
                        "rank": i,
                        "input": old[1][key],
                        "source": digest(out / "protocol.json"),
                        "codes": predict(plan, model, i - 1, prev["codes"]),
                    }
                )
            )
            if published or (part == "all" and i in PILOT):
                if read(out / key) != obj:
                    raise ValueError("Prediction drift")
            else:
                record_json(out / key, obj)
            files[key] = digest(out / key)
            if i % 50 == 0:
                print(i, flush=True)
        if not published:
            finish(out, part, files)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "root", "paired", "tower", "cells"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
