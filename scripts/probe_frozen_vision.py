"""Compare byte-matched image representations on topology retrieval, without drawing generation."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from extract_frozen_vision import verify
from mate_image_features import BLOCK, parts, protocol, validate
from predict_stitch_program import digest, read, record_json
from score_joint_runs import effect
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.train import target_of

MODES = ("cells", "global", "spatial", "fusion")
PAIRS = (
    ("global", "cells"),
    ("spatial", "cells"),
    ("fusion", "cells"),
    ("spatial", "global"),
) + tuple((k, "shift_" + k) for k in MODES)
FIELDS = ("panels", "multiset", "exact", "panels8", "multiset8", "exact8")


def descriptors(original, tower, split, n, meta):
    basic = []
    patches = []
    for start, path in parts(tower, split, n):
        old = original / path.name
        z = min(BLOCK, n - start)
        if meta["files"][path.name] != digest(path.with_suffix(".json")):
            raise ValueError("Feature seal mismatch")
        basic.append(validate(old, z))
        patches.append(
            verify(path, z, meta["source"], read(old.with_suffix(".json"))["renders"])
        )
    x = np.concatenate(patches)
    return dict(
        cells=np.concatenate(basic), spatial=x.reshape(n, -1), **{"global": x.mean(1)}
    )


def similarity(train, query):
    mean = train.mean(0)
    std = train.std(0, ddof=1).clip(0.01)

    def unit(rows):
        y = ((rows - mean) / std).clip(-5, 5)
        norm = np.linalg.norm(y, axis=1, keepdims=True)
        if not np.isfinite(norm).all() or norm.min() <= 1e-9:
            raise ValueError("Degenerate descriptor")
        return y / norm

    return unit(query) @ unit(train).T


def rank(train, query):
    scores = {k: similarity(train[k], query[k]) for k in MODES[:3]}
    scores["fusion"] = (scores["cells"] + scores["spatial"]) * 0.5
    return {
        k: np.argsort(-x, axis=1, kind="stable")[:, :8].tolist()
        for k, x in scores.items()
    }


def keys(paired, split, n):
    path = paired / f"geometry.{split}.jsonl"
    if digest(path) != read(paired / "paired.json")[split]["geometry"]["sha256"]:
        raise ValueError("Reference changes")
    result = []
    with path.open() as f:
        for row in map(json.loads, islice(f, n)):
            if row["split"] != split or row["task"] != "img2pat":
                raise ValueError("Invalid source")
            sizes, stitches = structure(json.loads(target_of(row)))
            result.append(
                (
                    len(sizes),
                    tuple(sorted(sizes.values())),
                    contour_key(sizes, stitches),
                )
            )
    if len(result) != n:
        raise ValueError("Truncated cohort")
    return result


def hits(train, truth, ids):
    if len(set(ids)) != 8 or len(ids) != 8 or min(ids) < 0 or max(ids) >= len(train):
        raise ValueError("Bad retrieval list")
    return [
        int(any(train[j][i] == v for j in ids[:k]))
        for k in (1, 8)
        for i, v in enumerate(truth)
    ]


def report(train, query, rankings):
    n = len(query)
    support = [{x[i] for x in train} for i in range(3)]
    available = [sum(x[i] in support[i] for x in query) for i in range(3)]
    out = []
    rows = []
    all_ids = {
        **rankings,
        **{"shift_" + k: v[-1:] + v[:-1] for k, v in rankings.items()},
    }
    for i, q in enumerate(query):
        rows.append({k: hits(train, q, ids[i]) for k, ids in all_ids.items()})
    totals = {k: np.array([x[k] for x in rows]) for k in all_ids}
    for k, v in totals.items():
        out.append(
            dict(
                method=k,
                n=n,
                supported_panels=available[0],
                supported_sizes=available[1],
                supported_exact=available[2],
                **dict(zip(FIELDS, v.sum(0), strict=True)),
            )
        )
    comp = []
    for a, b in PAIRS:
        z = totals[a] - totals[b]
        for field, x, bounds in zip(FIELDS, z.T, interval(z), strict=True):
            comp.append(effect("total", a, b, field, x, bounds))
    return rows, out, comp


def run(paired, original, tower, out, pilot):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    src = read(tower / "protocol.json")
    marker = tower / ("pilot.json" if pilot else "done.json")
    meta = read(marker)
    if (
        protocol(paired) != read(original / "protocol.json")
        or src["source"] != digest(original / "protocol.json")
        or src["code"] != digest(Path(__file__).with_name("extract_frozen_vision.py"))
        or src["helpers"] != signature(src["helpers"])
        or meta["source"] != digest(tower / "protocol.json")
    ):
        raise ValueError("Different roster")
    n, m = (128, 128) if pilot else (10000, 500)
    x, y = [
        descriptors(original, tower, k, z, meta) for k, z in (("train", n), ("val", m))
    ]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "rankings.json",
        {
            "source": digest(marker),
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("stitch_topology", "score_joint_runs", "summarize_visual_mates")
            ),
            "train": n,
            "val": m,
            "ids": rank(x, y),
        },
    )
    rankings = read(out / "rankings.json")["ids"]
    train = keys(paired, "train", n)
    query = keys(paired, "val", m)
    rows, summary, contrasts = report(train, query, rankings)
    record_json(
        out / "results.json", {"source": digest(out / "rankings.json"), "rows": rows}
    )
    write(out / "summary.csv", summary)
    write(out / "contrasts.csv", contrasts)
    print("complete", n, m, len(summary), len(contrasts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "original", "tower", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pilot", action="store_true")
    run(**vars(ap.parse_args()))
