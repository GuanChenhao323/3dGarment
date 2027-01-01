"""Recover only the reflection labels of the paired training designs."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations, islice
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json

from sewable.gen.stitch_program import targets

PAIRED = "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"
STUDY = "reflection_fit"
SPEC = Path("docs/reflected-vertices.md")


def pairs(source):
    labels = json.loads(source["messages"][-1]["content"][0]["text"])["constraints"]
    return {
        tuple(sorted((a, b)))
        for kind, a, b, _, direction in (c for c in labels if c[0] == "mirror")
        if abs(direction[0]) < 0.001
    }


def key(item):
    return tuple(item[k] for k in ("id", "design_id", "garment_id", "body_id"))


def row(item, i):
    geom = json.loads(item["geometry_text"])
    panels = {p["name"]: p["verts"] for p in geom["panels"]}
    links = pairs(item)
    good = 0
    for a, b in links:
        x = np.array(panels[a], float)
        y = np.array(panels[b], float)
        if x.shape != y.shape:
            continue
        r = (x - x.mean(0)) * [-1, 1] - (y - y.mean(0))[-np.arange(len(x))]
        good += int(np.max(np.abs(r)) <= 0.5)
    return {
        "rank": i,
        "panels": {k: len(v) for k, v in panels.items()},
        "links": [list(t) for t in sorted(links)],
        "aligned": good,
    }


def fit(rows):
    support = Counter()
    positives = Counter()
    for r in rows:
        p = r["panels"]
        for a, b in combinations(sorted(p), 2):
            if p[a] == p[b]:
                support[a, b, p[a]] += 1
        for a, b in r["links"]:
            if p[a] == p[b]:
                positives[a, b, p[a]] += 1
    return [
        [a, b, n, positives[a, b, n], v]
        for (a, b, n), v in sorted(support.items())
        if v >= 8 and positives[a, b, n] * 10 >= 9 * v
    ]


def extract(paired, source, full):
    if digest(paired / "paired.json") != PAIRED:
        raise ValueError("Changed paired data")
    config = read(paired / "paired.json")["train"]
    path = paired / "geometry.train.jsonl"
    if digest(path) != config["geometry"]["sha256"]:
        raise ValueError("Different training records")
    with path.open() as f:
        order = {
            key(r): (i, r["messages"][-1]["content"][0]["text"])
            for i, r in enumerate(map(json.loads, f), 1)
        }
    if len(order) != 10000:
        raise ValueError("Duplicated training ID")
    rows = {}
    excluded = Counter()
    h = hashlib.sha256()
    with source.open("rb") as f:
        for i, line in enumerate(f if full else islice(f, 128), 1):
            h.update(line)
            r = json.loads(line)
            if r["split"] != "train":
                raise ValueError("Unexpected source split")
            if key(r) in order:
                j, target = order[key(r)]
                if targets(r, excluded=excluded)["geometry"] != target or j in rows:
                    raise ValueError("Mismatched geometry or duplicate")
                rows[j] = row(r, j)
    if full and (
        h.hexdigest() != config["source_sha256"]
        or len(rows) != 10000
        or excluded != config["unstitched_relations"]
    ):
        raise ValueError(f"Training source mismatch ({len(rows)})")
    return {
        "paired": PAIRED,
        "input": h.hexdigest(),
        "lines": i,
        "unstitched_relations": dict(excluded),
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "rows": [rows[j] for j in sorted(rows)],
    }


def run(root, paired, source, full, published):
    if not root.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Use private root")
    out = root / STUDY
    path = out / ("all.json" if full else "first.json")
    if not published:
        data = extract(paired, source, full)
        out.mkdir(exist_ok=True)
        if full:
            first = read(out / "first.json")
            if not first["rows"] or any(
                data["rows"][r["rank"] - 1] != r for r in first["rows"]
            ):
                raise ValueError("Pilot changed")
        record_json(path, {**data, "rules": fit(data["rows"])})
    value = read(path)
    rows = value["rows"]
    if (
        value["code"] != digest(Path(__file__))
        or value["spec"] != digest(SPEC)
        or value["rules"] != fit(rows)
    ):
        raise ValueError("Label cache drift")
    print(
        path.name,
        digest(path),
        len(rows),
        sum(len(r["links"]) for r in rows),
        sum(r["aligned"] for r in rows),
        len(value["rules"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "source"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
