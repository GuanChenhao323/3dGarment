"""Reconstruct training role values and audit nested menus on frozen stitch orders."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from boundary_bundles import train_rows
from train_typed_links import label_row

from experiments.structure import contact_type_support as s

m = s.m
WIDTHS = (1, 3, 7, 15, 0)


def histories(data, paired, n):
    cfg = {"paired": m.digest(paired / "paired.json")}
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if (
        m.digest(data / "program.npy")
        != m.read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Training label drift")
    values = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    starts = np.cumsum([0] + list(map(len, vocab)))[:-1]
    out = defaultdict(list)
    for i, (a, b) in enumerate(pairwise(offsets)):
        v = [opts[h] for opts, h in zip(vocab, y[i].numpy() - starts, strict=True)]
        selection = dict(zip(keys, v, strict=True))
        for key, roles, amounts in label_row(keys, v, seq[a:b], values[a:b]):
            for addr, role, t in zip(selection[key], roles, amounts, strict=True):
                out[(*key, *addr), role].append(t)
    return out


def expand(bank, data, width):
    used = set()
    result = []
    for address, roles in bank:
        new = []
        for role, median, count in roles:
            k = tuple(address), role
            source = data[k]
            if len(source) != count or float(np.median(source)) != median or k in used:
                raise ValueError("Changed decoder labels")
            used.add(k)
            if width:
                options = np.quantile(
                    source, np.arange(1, width + 1) / (width + 1)
                ).tolist()
            else:
                options = source
            new.extend([role, v, count] for v in sorted({median, *options}))
        result.append((address, new))
    if used != data.keys():
        raise ValueError("Missing roles")
    return result


def measure(samples, bank):
    scores = defaultdict(list)
    for r, grade, target in samples:
        for pool in ("star", "keep"):
            if not r[pool]:
                continue
            values = defaultdict(list)
            for k in r["scores"]:
                if pool == "star" and k not in grade["membership"]["star"]:
                    continue
                pred = grade["plans"][k]["source"]
                parts, choices = s.options(pred, bank)
                for method in ("exact", "flag"):
                    values[method].append(
                        s.costs(parts, target, choices[method])["full"]
                    )
            for method, nums in values.items():
                scores[pool, method].append(min(nums))
    return scores


def summarize(results):
    out = []
    for k, base in results[1].items():
        prev = base
        for w in WIDTHS:
            values = results[w][k]
            if any(a < b for a, b in zip(prev if w else base, values, strict=True)):
                raise ValueError("Nonmonotonic oracle")
            out.append(
                {
                    "pool": k[0],
                    "menu": k[1],
                    "width": w,
                    "n": 42,
                    "ordered": len(values),
                    "full": values.count(0),
                    "errors": sum(values),
                    "gains": values.count(0) - base.count(0),
                }
            )
            prev = values
    return out


def run(features, data, root, paired, refs, published):
    import csv

    m.private(root)
    a = m.g.graphs.verify(root / m.STUDY, s.prior.RECEIPT)
    b = m.g.graphs.verify(root / m.g.STUDY, m.prior.RECEIPT)
    if m.read(a[0] / "protocol.json") != m.protocol(features, paired, refs) or m.read(
        b[0] / "protocol.json"
    ) != m.g.protocol(features, paired, refs):
        raise ValueError("Changed fit")
    bank = m.g.tr.model.vocabulary(root).bank
    if not histories(data, paired, 128):
        raise ValueError("No training values")
    history = histories(data, paired, 10000)
    if sum(map(len, history.values())) != 301662:
        raise ValueError("Wrong denominator")
    samples = []
    novel = 0
    for i, ref in enumerate(m.cohort(paired, refs), 1):
        row = m.checked(*a, i)
        if row["input"][0] != b[1][f"case_{i:03d}.json"]:
            raise ValueError("Unpaired result")
        novel += row["novel"]
        if not row.get("keep"):
            continue
        target = m.rings(
            m.annotated(
                m.structure(json.loads(ref["geometry_text"])),
                truth=m.expected(*m.reference(ref)),
            ),
            True,
        )
        samples.append((row, m.checked(*b, i), target))
    if novel != 42 or len(samples) != 12:
        raise ValueError("Wrong support")
    results = {w: measure(samples, s.menus(expand(bank, history, w))) for w in WIDTHS}
    table = summarize(results)
    with Path("reports/contact_type_support.csv").open(encoding="ascii") as f:
        baseline = {(r["pool"], r["menu"]): r for r in csv.DictReader(f)}
    for r in table:
        if r["width"] == 1:
            v = baseline[r["pool"], r["menu"]]
            if r["full"] != int(v["full"]) or r["errors"] != int(v["full_errors"]):
                raise ValueError("Median drift")
    blob = m.render(table)
    if published and blob != Path("reports/contact_value_support.csv").read_bytes():
        raise ValueError("Table drift")
    print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
