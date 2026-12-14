"""Fit two five-class baselines from the same training stitches and different label sources."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration, measured
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

SOURCES = ("length", "procedure")


def addresses(g):
    sizes = {p["name"]: len(p["edges"]) for p in g["panels"]}
    sewn = {(p, i) for a, b, _ in g["stitches"] for p, i in (a, b)}
    if len(sewn) != 2 * len(g["stitches"]) or len(sizes) != len(g["panels"]):
        raise ValueError("Duplicate addresses")

    def word(p, i):
        if not 0 <= i < sizes[p]:
            raise ValueError("Invalid port")
        return "".join(
            "1" if (p, (i + j) % sizes[p]) in sewn else "0" for j in range(sizes[p])
        )

    for u, v, f in g["stitches"]:
        a, b = sorted([tuple(u), tuple(v)])
        s, t = word(*a), word(*b)
        # Both local words are rooted at their respective stitch endpoints.
        yield (
            int(tuple(u) != a),
            (
                compact([a, b, f, sizes[a[0]], sizes[b[0]]]),
                compact([a, b, f]),
                compact([min(s, t), max(s, t), f, a[0] == b[0]]),
            ),
            int(s > t),
            s == t,
        )


def swap(c):
    return 0 if not c else 1 + ((c - 1) ^ 1)


def vote(values):
    count = Counter(c for c, _ in values)
    cls = min(count, key=lambda k: (-count[k], k))
    z = median(v for k, v in values if k == cls)
    if not cls:
        return [0, 0]
    ratio = math.exp(z)
    return [cls, min(0.5, max(0.0, ratio - 1)) if cls < 3 else max(1.1, ratio)]


def fit(items):
    pools = [defaultdict(list) for _ in range(3)]
    n = 0
    for obj in items:
        rows = list(addresses(obj))
        for (side, keys, rev, tie), m, code in zip(
            rows, measured(obj), obj["relations"], strict=True
        ):
            decl = declaration(code)
            for j, key in enumerate(keys):
                # Anonymous equal words cannot determine a donor under swapping.
                if j == 2 and tie:
                    continue
                flip = side ^ (rev if j == 2 else 0)
                pools[j][key].append(
                    tuple((swap(c) if flip else c, z) for c, z, _ in (m, decl))
                )
            n += 1
    tables = [
        {key: [vote(x) for x in zip(*group, strict=True)] for key, group in p.items()}
        for p in pools
    ]
    return tables, n


def predict(obj, tables):
    result = {k: [] for k in SOURCES}
    coverage = [0] * 4
    for side, keys, rev, tie in addresses(obj):
        for j, (key, table) in enumerate(zip(keys, tables, strict=True)):
            if key in table and (j != 2 or not tie):
                vals = table[key]
                break
        else:
            j = 3
            vals = [[0, 0], [0, 0]]
        coverage[j] += 1
        flip = side ^ (rev if j == 2 else 0)
        for k, (c, val) in zip(SOURCES, vals, strict=True):
            result[k].append(
                0
                if not c
                else ["ease" if c < 3 else "gather", ((c - 1) % 2) ^ flip, val]
            )
    return result, coverage


def config(data):
    src = data / "program.train.jsonl"
    cfg = read(data / "paired.json")
    if (
        cfg["sizes"] != {"train": 10000, "val": 500}
        or digest(src) != cfg["train"]["program"]["sha256"]
    ):
        raise ValueError("Training data drift")
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            ("prepare_anonymous", "probe_mate_length", "audit_stitch_novelty")
        ),
        "paired": digest(data / "paired.json"),
        "source": cfg["train"]["program"]["sha256"],
        "engine": digest(Path("sewable/gen/train.py")),
    }


def load(data, out, part):
    meta = read(out / "protocol.json")
    proof = read(out / part / "done.json")
    src = out / part / "lookup.json"
    if not (
        meta == config(data)
        and proof["source"] == digest(out / "protocol.json")
        and proof["tables"] == digest(src)
        and proof["rows"] == (128 if part == "first" else 10000)
    ):
        raise ValueError("Wrong lookup")
    return read(src)


def run(data, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private artifacts")
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", config(data))
    if not first:
        load(data, out, "first")
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    n = 128 if first else 10000

    def items():
        count = 0
        for row in records(data / "program.train.jsonl"):
            if first and count == n:
                break
            if row["split"] != "train":
                raise ValueError("Validation leakage")
            count += 1
            yield json.loads(target_of(row))
        if count != n:
            raise ValueError("Missing rows")

    tables, total = fit(items())
    record_json(folder / "lookup.json", tables)
    sizes = list(map(len, tables))
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "tables": digest(folder / "lookup.json"),
            "rows": n,
            "seams": total,
            "sizes": sizes,
        },
    )
    print(n, total, sizes, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
