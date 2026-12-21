"""Upper bounds from widening the operation vocabulary at a fixed signed order."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from read_bundle_roles import emit
from scipy.optimize import linear_sum_assignment

from experiments.structure import type_confusion_bounds as prior

m = prior.m
SPEC = Path("docs/contact-type-support.md")
METHODS = ("emitted", "exact", "flag", "pair")


def entry(op):
    return tuple(op) if op else ("seam_equal", 0, None)


def menus(bank):
    out = defaultdict(set)
    for (p, q, i, j, f), values in bank:
        a, b = (p, i), (q, j)
        if f >= 2:
            a, b = b, a
        for t, x, _ in values:
            val = entry(emit((t - 2 if t > 4 else t, x), 0))
            for k in ((a, b, f % 2), (a[0], b[0], f % 2), (a[0], b[0])):
                out[k].add(val)
    return dict(out)


def options(plan, bank):
    sizes, links = m.named(plan)
    labels = m.annotated((sizes, links), ops=plan["operations"])
    choices = {name: {} for name in METHODS}
    for (a, b, f), op in zip(links, plan["operations"], strict=True):
        vals = [{entry(op)}, bank[a, b, f], bank[a[0], b[0], f], bank[a[0], b[0]]]
        if any(not x <= y for x, y in itertools.pairwise(vals)):
            raise ValueError("Menu drift")
        for h, opts in zip(METHODS, vals, strict=True):
            for j, u in enumerate((a, b)):
                choices[h][u] = [
                    (k, j == side and k != "seam_equal", v, None) for k, side, v in opts
                ]
    return m.rings(labels, True), choices


def costs(parts, targets, choices):
    n = len(parts)
    w = np.full((3, n, n), np.inf)
    for i, a in enumerate(parts):
        for j, b in enumerate(targets):
            for v in b:
                mapping = m.dist.extend(a, b, min(a), v)
                if mapping is None:
                    continue
                scores = []
                for x, y in mapping.items():
                    mate = a[x][1]
                    if mate is None or x > mate:
                        continue
                    scores.append(max(m.dist.quality(op, b[y][3]) for op in choices[x]))
                for u, level in enumerate((2, 3, 4)):
                    w[u, i, j] = min(w[u, i, j], sum(s < level for s in scores))
    return {
        k: int(t[linear_sum_assignment(t)].sum())
        for k, t in zip(("kind", "direction", "full"), w, strict=True)
    }


def evaluate(row, grade, ref, bank):
    truth = m.rings(
        m.annotated(
            m.structure(json.loads(ref["geometry_text"])),
            truth=m.expected(*m.reference(ref)),
        ),
        True,
    )
    records = {}
    for k, z in row["scores"].items():
        parts, choices = options(grade["plans"][k]["source"], bank)
        scores = {name: costs(parts, truth, c) for name, c in choices.items()}
        emitted = scores["emitted"]
        if emitted["kind"] != z["address"] or any(
            int(not v) != grade["assisted"][k][field] for field, v in emitted.items()
        ):
            raise ValueError("Mismatch against original positions")
        for field in emitted:
            values = [scores[name][field] for name in METHODS]
            if values != sorted(values, reverse=True):
                raise ValueError("Non-nested menus")
        records[k] = scores
    return records


def summarize(records):
    rows = []
    for (pool, name), items in records.items():
        row = {"pool": pool, "menu": name, "n": 42, "ordered": len(items)}
        for field in ("kind", "direction", "full"):
            row[field] = sum(v[field] == 0 for v in items)
            row[field + "_errors"] = sum(v[field] for v in items)
        rows.append(row)
    return rows


def run(features, root, paired, refs, published):
    m.private(root)
    archive = m.g.graphs.verify(root / m.STUDY, prior.RECEIPT)
    old = m.g.graphs.verify(root / m.g.STUDY, m.prior.RECEIPT)
    for src, stamp in (
        (archive, m.protocol(features, paired, refs)),
        (old, m.g.protocol(features, paired, refs)),
    ):
        if m.read(src[0] / "protocol.json") != stamp:
            raise ValueError("Source drift")
    bank = menus(m.g.tr.model.vocabulary(root).bank)
    records = {(pool, h): [] for pool in ("star", "keep") for h in METHODS}
    novel = 0
    for i, ref in enumerate(m.cohort(paired, refs), 1):
        row = m.checked(*archive, i)
        if row["input"][0] != old[1][f"case_{i:03d}.json"]:
            raise ValueError("Grade drift")
        if not row["novel"]:
            continue
        novel += 1
        if not row["keep"]:
            continue
        grade = m.checked(*old, i)
        result = evaluate(row, grade, ref, bank)
        for pool in ("star", "keep"):
            if not row[pool]:
                continue
            keys = [
                k for k in result if pool == "keep" or k in grade["membership"]["star"]
            ]
            for h in METHODS:
                records[pool, h].append(
                    {
                        f: min(result[k][h][f] for k in keys)
                        for f in ("kind", "direction", "full")
                    }
                )
    if novel != 42:
        raise ValueError("Wrong denominator")
    blob = m.render(summarize(records))
    if published and blob != Path("reports/contact_type_support.csv").read_bytes():
        raise ValueError("Table drift")
    print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
