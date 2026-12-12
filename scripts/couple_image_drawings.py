"""Couple image-only drawings using frozen proposals. No validation patterns or scores as input."""

import argparse
from pathlib import Path

import numpy as np
from coupled_drawing import basis, design
from draw_image_incidence import inventory
from generate_coupled_panels import generate, programs
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json

ARMS = ("equal", "visual_geometry", "visual_program")


def inputs(paired, features, model, graphs, draw, rules):
    cfg = read(model / "protocol.json")
    graph = read(graphs / "protocol.json")
    draft = read(draw / "protocol.json")
    head = read(rules / "protocol.json")
    train = paired / "geometry.train.jsonl"
    if (
        any(m["pilot"] for m in (cfg, graph, draft, head))
        or cfg["paired"] != digest(paired / "paired.json")
        or graph["fit"] != digest(model / "protocol.json")
        or graph["graphs"] != digest(graphs / "graphs.json")
        or draft["graphs"] != digest(graphs / "protocol.json")
        or draft["method"] != "joint"
        or draft["predictions"] != digest(draw / "predictions.json")
        or head["rules"] != digest(rules / "rules.json")
        or head["drawing"] != digest(draw / "protocol.json")
        or read(paired / "paired.json")["train"]["geometry"]["sha256"] != digest(train)
        or cfg["blocks"]
        != [
            digest(p.with_suffix(".json"))
            for s, n in (("train", 10000), ("val", 500))
            for _, p in parts(features, s, n)
        ]
    ):
        raise ValueError("Unverified frozen image-only input")
    x, v = [load(features, s, False) for s in ("train", "val")]
    mean, std = x.mean(0), np.maximum(x.std(0, ddof=1), 0.01)
    x, v = [np.clip((a - mean) / std, -5, 5) for a in (x, v)]
    distance = (
        (v * v).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2 * v @ x.T
    ) / x.shape[1]
    table, vocab = inventory(train, len(x))
    return table, vocab, distance


def run(paired, features, model, graphs, draw, rules, out, pilot):
    table, vocab, distance = inputs(paired, features, model, graphs, draw, rules)
    source = read(draw / "predictions.json")
    labels = read(rules / "rules.json")
    if len(source) != 500 or len(labels) != 500:
        raise ValueError("Expected full development set")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scripts": {
                name: digest(Path(__file__).with_name(name + ".py"))
                for name in (
                    "coupled_drawing",
                    "generate_coupled_panels",
                    "draw_image_incidence",
                )
            },
            "rules": digest(rules / "protocol.json"),
            "arms": list(ARMS),
            "n": 500,
        },
    )
    for i in range(1, 1 + (8 if pilot else 500)):
        r, prop = source[i - 1], labels[i - 1]
        path = out / f"case_{i:03d}.json"
        if not (
            r["rank"] == prop["rank"] == i and r["status"] == prop["status"] == "ok"
        ):
            raise ValueError("Unexpected source or rule status in frozen cohort")
        if not path.exists():
            g = r["geometry"]
            data = basis(g, table, vocab, distance[i - 1])
            prepared = design(g, data)
            plans = programs(g, prop)
            variants = {}
            for m in ARMS:
                try:
                    variants[m] = generate(g, data, prepared, plans[m])
                except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as e:
                    variants[m] = {"error": str(e)}
            record_json(path, {"rank": i, "variants": variants})
        item = read(path)
        if item["rank"] != i or set(item["variants"]) != set(ARMS):
            raise ValueError("Mixed checkpoint")
        if i % 50 == 0:
            print(i, flush=True)
    print("complete", i)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "features", "model", "graphs", "draw", "rules", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
