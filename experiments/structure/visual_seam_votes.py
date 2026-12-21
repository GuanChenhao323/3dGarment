"""Blind local voting over observed amounts compatible with the predicted stitch."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_realized_graphs import named
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve

from experiments.structure import contact_instructions as image
from experiments.structure import contact_value_support as source
from sewable.gen.stitch_program import compact

base = image.base
STUDY = "visual_seam_votes"
SPEC = Path("docs/visual-seam-votes.md")
METHODS = ("pooled", "exact", "frequency", "shift")
LIMIT = 128


def keys(links):
    rows = defaultdict(dict)
    for a, b, f in links:
        for (p, i), (q, _) in ((a, b), (b, a)):
            if i in rows[p]:
                raise ValueError("Duplicate endpoint")
            rows[p][i] = (q, f)
    contexts = {}
    for p, row in rows.items():
        indices = sorted(row)
        for j, i in enumerate(indices):
            contexts[p, i] = (
                row[indices[j - 1]],
                row[indices[(j + 1) % len(row)]],
                len(row),
            )
    for a, b, f in links:
        a, b = tuple(a), tuple(b)
        yield (a, b, f), (a[0], b[0], f), contexts[a] + contexts[b]


def encode(op):
    return (image.role(op, 0), float(op[2]) if op else 0.0)


def training(paired, n):
    samples = defaultdict(list)
    for i, _, g in base.rows(paired, "program", 0, n):
        panels = {p["name"]: p for p in g["panels"]}
        for (a, b, ctx), op, link in zip(
            keys(g["stitches"]), g["relations"], g["stitches"], strict=True
        ):
            length = 0.0
            if op:
                p, k = link[1 - op[1]]
                length = float(curve(panels[p], k).length())
                if not np.isfinite(length) or length <= 0:
                    raise ValueError("Bad training receiver")
            row = (i - 1, ctx, encode(op), length)
            samples[a].append(row)
            samples[b].append(row)
    if n == 10000 and sum(map(len, samples.values())) != 603324:
        raise ValueError("Missing stitches")
    return samples


def prepare(rows, menu, freq=None):
    if freq is None:
        freq = Counter(op for _, _, op, _ in rows)
    choices = sorted(menu)
    if not choices:
        raise ValueError("No actions")
    values = np.array([v for _, v in choices])
    classes = np.array([k for k, _ in choices])
    start = {}
    for c in np.unique(classes):
        ix = np.flatnonzero(classes == c)
        start[c] = (ix[0], values[ix])
    spans = []
    for _, _, (c, t), length in rows:
        offset, opts = start[c]
        if c:
            radius = 3 * (t + int(c < 3)) / length
            lo = int(np.searchsorted(opts, t - radius, side="left"))
            hi = int(np.searchsorted(opts, t + radius, side="right"))

            # Resolve near-boundary cases with the evaluator's arithmetic.
            def hit(j, opts=opts, t=t, length=length, c=c):
                return abs(opts[j] - t) * length / (t + int(c < 3)) <= 3

            while lo > 0 and hit(lo - 1):
                lo -= 1
            while lo < len(opts) and not hit(lo) and opts[lo] < t:
                lo += 1
            while hi < len(opts) and hit(hi):
                hi += 1
            while hi > 0 and not hit(hi - 1) and opts[hi - 1] > t:
                hi -= 1
            if hi < lo:
                raise ValueError("Invalid interval")
        else:
            lo, hi = 0, 1
        spans.append((offset + lo, offset + hi))
    unique = sorted({z[1] for z in rows})
    idx = {v: i for i, v in enumerate(unique)}
    return (
        choices,
        np.array([freq[v] for v in choices]),
        np.array([z[0] for z in rows]),
        unique,
        np.array([idx[z[1]] for z in rows]),
        np.array(spans).T,
    )


def vote(table, context, similarity, limit=LIMIT):
    choices, freq, ids, contexts, labels, (lo, hi) = table
    if len(choices) == 1:
        return choices[0]
    weight = np.array(
        [4 ** sum(a == b for a, b in zip(v, context, strict=True)) for v in contexts],
        dtype=np.int64,
    )[labels]
    if similarity is not None:
        available = np.unique(ids)
        if len(available) > limit:
            top = available[np.argsort(-similarity[available], kind="stable")[:limit]]
            allowed = np.zeros(len(similarity), bool)
            allowed[top] = True
            weight = weight * allowed[ids]
    diff = np.zeros(len(choices) + 1, np.int64)
    np.add.at(diff, lo, weight)
    np.add.at(diff, hi, -weight)
    scores = np.cumsum(diff[:-1])
    ties = np.flatnonzero(scores == scores.max())
    return choices[ties[np.argmax(freq[ties])]]


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "image": image.stamp(features, paired),
        "reader": digest(Path(image.__file__)),
        "amounts": digest(Path(source.__file__)),
        "vocab": source.s.m.g.tr.model.draw.FREE,
        "menus": digest(Path(source.s.__file__)),
    }


def fit(features, data, paired, root, tower, cells, n):
    samples = training(paired, n)
    if n == 128:
        row = next(iter(samples.values()))
        vote(prepare(row, {z[2] for z in row}), row[0][1], np.ones(n))
        return None
    bank = source.s.m.g.tr.model.vocabulary(root).bank
    trained = source.histories(data, paired, n)
    expanded = source.s.menus(source.expand(bank, trained, 0))
    frequencies = defaultdict(Counter)
    for ((p, q, i, j, f), r), values in trained.items():
        a, b = (p, i), (q, j)
        if f >= 2:
            a, b = b, a
        labels = Counter(
            encode(source.s.emit((r - 2 if r > 4 else r, t), 0)) for t in values
        )
        for k in ((a, b, f % 2), (a[0], b[0], f % 2)):
            frequencies[k].update(labels)
    tables = {}
    for k, rows in samples.items():
        menu = {
            (0, 0.0) if kind == "seam_equal" else encode((kind, j, t))
            for kind, j, t in expanded[k]
        }
        if not frequencies[k].keys() <= menu or sum(frequencies[k].values()) != len(
            rows
        ):
            raise ValueError("Unaligned labels")
        tables[k] = prepare(rows, menu, frequencies[k])
    del samples, expanded, trained
    kernel = image.kernel(features, tower, cells, n)
    return tables, np.round(kernel[n:, :n], 12), source.s.menus(bank)


def predict(plan, fit, i):
    tables, similarity, bank = fit
    s = plan["source"]
    if s["operations"] != plan["partners"]["operations"]:
        raise ValueError("Changed ordering")
    result = {method: [] for method in METHODS}
    for (a, b, ctx), op in zip(keys(named(s)[1]), s["operations"], strict=True):
        if source.s.entry(op) not in bank[a]:
            raise ValueError("Unknown original operation")
        for method in METHODS:
            table = tables[a if method == "exact" else b]
            j = (i + int(method == "shift")) % len(similarity)
            choice = vote(table, ctx, None if method == "frequency" else similarity[j])
            result[method].append(image.emit(*choice, 0))
    return result


def inputs(root, paired):
    folder, proof = image.archives(root, False)
    if read(folder / "protocol.json") != image.stage.model.stamp(paired):
        raise ValueError("Plan drift")
    return folder, proof


def run(features, data, root, paired, tower, cells, published):
    private(root)
    src = inputs(root, paired)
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
            obj = json.loads(
                compact(
                    {
                        "rank": i,
                        "input": src[1][key],
                        "source": digest(out / "protocol.json"),
                        "codes": predict(plan, model, i - 1),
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
