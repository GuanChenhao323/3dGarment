"""Audit equal-budget edge layouts with supplied complete seam instructions."""

import argparse
import json
import math
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from predict_stitch_program import digest, read
from score_rule_recovery import pair

from experiments.structure import grade_count_prefix as grade
from experiments.structure import packed_seam_queries as core
from sewable.gen.train import target_of

store = grade.store
STUDY = "packed_query_audit"
SPEC = Path("docs/packed-seam-queries.md")
MAX = ("panels", "width", "edges", "sewn", "actions")
FIELDS = (
    "panel23",
    "width14",
    "sewn56",
    "grid",
    "grid56",
    "pool322",
    "pool56",
    "roundtrip",
)


def check(d, ops, tokens=None):
    sizes, seams = d
    lut = {k: i for i, k in enumerate(sizes)}
    seq = list(sizes.values())
    links = sorted(
        ((lut[p], i), (lut[q], j), f, op)
        for ((p, i), (q, j), f), op in zip(seams, ops, strict=True)
    )
    out = core.decode(*core.encode(seq, links))
    if out != (seq, links):
        raise ValueError("Query drift")
    compiled = core.compile_plan(*out)
    decoded, edges = grade.named(compiled)
    if (
        decoded != dict(enumerate(seq))
        or sorted(
            (*seam, op) for seam, op in zip(edges, compiled["operations"], strict=True)
        )
        != links
    ):
        raise ValueError("Program drift")
    if tokens is not None and compiled["actions"] != tokens:
        raise ValueError("Reference action drift")
    p, w, e, s = len(seq), max(seq), sum(seq), len(links) * 2
    grid = p <= 23 and w <= 14
    pool = e <= core.BUDGET
    return dict(
        zip(
            MAX + FIELDS,
            map(
                int,
                (
                    p,
                    w,
                    e,
                    s,
                    len(compiled["actions"]),
                    p <= 23,
                    w <= 14,
                    s <= 56,
                    grid,
                    grid and s <= 56,
                    pool,
                    pool and s <= 56,
                    1,
                ),
            ),
            strict=True,
        )
    )


def training(data, paired, n):
    src = paired / "geometry.train.jsonl"
    cfg = read(data / "protocol.json")
    if digest(src) != read(paired / "paired.json")["train"]["geometry"][
        "sha256"
    ] or any(
        digest(data / f) != cfg["files"][f] for f in ("program.npy", "shapes.npz")
    ):
        raise ValueError("Training drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        offsets = z["offsets"]
        tokens = z["steps"][:, 0]
    labels = np.load(data / "program.npy", allow_pickle=False)
    if (
        len(offsets) != 10001
        or offsets[0]
        or not offsets[-1] == len(labels) == len(tokens)
    ):
        raise ValueError("Training size")
    rows = []
    source = zip(pairwise(offsets), records(src), strict=True)
    for (start, end), row in source if n == 10000 else islice(source, n):
        d = grade.structure(json.loads(target_of(row)))
        sizes, seams = d
        pos = {}
        offset = start
        for p, k in sizes.items():
            pos[p] = offset
            offset += k + 1
        if offset != end or row["split"] != "train" or list(sizes) != sorted(sizes):
            raise ValueError("Unaligned training source")
        ops = []
        for a, b, _ in seams:
            p, i = min(a, b)
            c, r = labels[pos[p] + i]
            if c not in (0, 1, 2, 3, 4):
                raise ValueError("Unexpected direction")
            ops.append(
                0
                if c == 0
                else ["ease", int(c) - 1, math.expm1(float(r))]
                if c < 3
                else ["gather", int(c) - 3, math.exp(float(r))]
            )
        rows.append(check(d, ops, tokens[start:end].tolist()))
        if len(rows) % 2000 == 0:
            print("training", len(rows), flush=True)
    if len(rows) != n:
        raise ValueError("Incomplete training")
    return rows


def development(ref):
    d = grade.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    ops = []
    for a, b, _ in d[1]:
        kind, donor, r, _ = truth.pop(pair(a, b))
        if donor not in (a, b):
            raise ValueError("Missing donor")
        ops.append(0 if kind == "seam_equal" else [kind, int(donor == b), float(r)])
    if truth:
        raise ValueError("Unused reference")
    return check(d, ops)


def tables(rows):
    out = []
    for group, n in {"train": 10000, **grade.SIZES}.items():
        items = (
            [x for r in rows for x in r["training"]]
            if group == "train"
            else [r["dev"] for r in rows if group == "all" or r[group]]
        )
        if len(items) != n:
            raise ValueError("Group size")
        out.append(
            {
                "group": group,
                "n": n,
                **{"max_" + k: max(x[k] for x in items) for k in MAX},
                **{k: sum(x[k] for x in items) for k in FIELDS},
            }
        )
    return {"packed_query_capacity.csv": out}


def run(root, paired, refs, data, full, published):
    old = read(root / "height_grade/protocol.json")
    if old["paired"] != digest(paired / "paired.json") or old["refs"] != digest(refs):
        raise ValueError("Input drift")
    tag = {
        "code": digest(Path(__file__)),
        "core": digest(Path(core.__file__)),
        "spec": digest(SPEC),
        "archives": {"height_grade": grade.OLD["height_grade"]},
        "paired": old["paired"],
        "refs": old["refs"],
        "data": digest(data / "protocol.json"),
        "helpers": grade.pred.dec.signature(
            (
                "anonymous_pattern",
                "boundary_bundles",
                "stitch_topology",
                "score_stitch_program",
                "score_rule_recovery",
                "score_coupled_images",
                "audit_realized_graphs",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    train = training(data, paired, 10000 if full else 8)
    pop = list(grade.cohort(paired, refs))

    def process(i, items, sig):
        (hist,) = items
        # Keep the pilot prefix identical and partition the remaining 9,992 records exactly once.
        shard = train[i - 1 : i] if i <= 8 else train[i - 1 :: 492]
        return {
            **{k: hist[k] for k in ("unseen", "novel")},
            "dev": development(pop[i - 1]),
            "training": shard,
        }

    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
