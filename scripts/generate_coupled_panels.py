"""Draw paired variants on the known-graph, unseen-structure validation diagnostic."""

import argparse
from pathlib import Path

import numpy as np
from coupled_drawing import basis, design, draw, fit
from draw_image_incidence import inventory
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from summarize_visual_archive import rows

from sewable.gen.stitch_program import compact

ARMS = ("equal", "visual_geometry", "visual_program", "declared")


def programs(g, proposal):
    plans = {"equal": [["seam_equal", *sorted([a, b])] for a, b, _ in g["stitches"]]}
    for m in ARMS[1:3]:
        _, ops, reason = parse_output(
            compact({**g, "relations": proposal[m]}), "program"
        )
        if reason or not ops:
            raise ValueError("Invalid learned program")
        plans[m] = ops
    return plans


def generate(g, data, prepared, ops):
    delta = fit(ops, prepared)
    obj, motion = draw(g, data, delta)
    return {
        "geometry": obj,
        "drawing_l1": motion,
        "adjustments": {k: v.tolist() for k, v in delta.items()},
    }


def run(paired, features, model, study, grading, out, pilot):
    cfg = read(model / "protocol.json")
    graph = read(study / "given/protocol.json")
    drawing = read(study / "draw/protocol.json")
    head = read(study / "rules/protocol.json")
    score = read(grading / "protocol.json")
    train = paired / "geometry.train.jsonl"
    blocks = [
        digest(p.with_suffix(".json"))
        for s, n in (("train", 10000), ("val", 500))
        for _, p in parts(features, s, n)
    ]
    if (
        blocks != cfg["blocks"]
        or cfg["paired"] != digest(paired / "paired.json")
        or graph["fit"] != digest(model / "protocol.json")
        or drawing["graphs"] != digest(study / "given/protocol.json")
        or drawing["method"] != "given"
        or drawing["predictions"] != digest(study / "draw/predictions.json")
        or head["rules"] != digest(study / "rules/rules.json")
        or head["drawing"] != digest(study / "draw/protocol.json")
        or score["rules"] != digest(study / "rules/protocol.json")
        or read(paired / "paired.json")["train"]["geometry"]["sha256"] != digest(train)
    ):
        raise ValueError("Different input or visual prediction")
    ranks = [
        int(r["rank"])
        for r in rows(grading / "cases.csv")
        if r["method"] == "raw" and r["unseen"] == "1"
    ]
    if len(set(ranks)) != 111:
        raise ValueError("Wrong unseen subset")
    source = read(study / "draw/predictions.json")
    rules = read(study / "rules/rules.json")
    x, v = [load(features, s, False) for s in ("train", "val")]
    mean, std = x.mean(0), np.maximum(x.std(0, ddof=1), 0.01)
    x, v = [np.clip((a - mean) / std, -5, 5) for a in (x, v)]
    distance = (
        (v * v).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2 * v @ x.T
    ) / x.shape[1]
    table, vocab = inventory(train, len(x))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "lp": digest(Path(__file__).with_name("coupled_drawing.py")),
            "grading": digest(grading / "cases.csv"),
            "model": digest(model / "protocol.json"),
            "rules": score["rules"],
            "ranks": ranks,
        },
    )
    for pos, i in enumerate(ranks[:4] if pilot else ranks, 1):
        output = out / f"case_{i:03d}.json"
        if output.exists():
            if read(output)["rank"] != i:
                raise ValueError("Mismatched checkpoint")
            continue
        r, prop = source[i - 1], rules[i - 1]
        if not (
            r["rank"] == i == prop["rank"] and r["status"] == prop["status"] == "ok"
        ):
            raise ValueError("No initial shape")
        g = r["geometry"]
        data = basis(g, table, vocab, distance[i - 1])
        prepared = design(g, data)
        proposals = programs(g, prop)
        variants = {m: generate(g, data, prepared, ops) for m, ops in proposals.items()}
        # Only this privileged diagnostic can use the declared factors.
        truth = read(grading / output.name)["trace"]["declarations"]
        variants["declared"] = generate(g, data, prepared, truth)
        record_json(output, {"rank": i, "variants": variants})
        if pos % 10 == 0:
            print(pos, flush=True)
    print("complete", 4 if pilot else len(ranks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "features", "model", "study", "grading", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
