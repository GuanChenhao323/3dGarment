"""Report selected topology separately from reference-query recall on sealed plan sets."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_sewn_order import LEVELS, levels, sewn
from audit_stitch_novelty import records, support
from beam_prefix import archive
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import Inventory, contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.train import target_of

METRICS = ("panels", "stitches", *LEVELS)
METHODS = ("prefix", "sum", "mean", "any", "union")
DIVERSITY = ("paths", "counts", "orders", "graphs", "retained")
PAIRINGS = [
    ("sum", "prefix"),
    ("mean", "prefix"),
    ("mean", "sum"),
    ("union", "prefix"),
    ("any", "sum"),
]


def index(paired):
    f = paired / "geometry.train.jsonl"
    if digest(f) != read(paired / "paired.json")["train"]["geometry"]["sha256"]:
        raise ValueError("Stale training archive")
    lut = Inventory()
    ids = set()
    oriented = set()
    for v in records(f):
        if v["split"] != "train" or v["design_id"] in ids:
            raise ValueError("Training mix")
        data = structure(json.loads(target_of(v)))
        lut.add(data)
        ids.add(v["design_id"])
        oriented.add(sewn(data, True))
    if len(ids) != 10000:
        raise ValueError("Wrong training set")
    return lut, ids, oriented


def counts(data):
    return (len(data[0]), len(data[1]))


def compare(data, target):
    if data is None:
        return dict.fromkeys(METRICS, 0)
    return {
        "panels": int(len(data[0]) == len(target[0])),
        "stitches": int(len(data[1]) == len(target[1])),
        **levels(data, target),
    }


def maxima(stats):
    return {k: max((s[k] for s in stats), default=0) for k in METRICS}


def evaluate(row, target):
    paths = row["beam"]
    one = row["one"]
    primary = compare(shape(one[0]["actions"]) if one else None, target)
    graphs = [shape(b["actions"]) for b in paths]
    cases = [compare(g, target) for g in graphs]
    result = {
        "prefix": primary,
        "any": maxima(cases),
        "union": maxima([primary, *cases]),
    }
    for m, j in row["picks"].items():
        result[m] = cases[j] if j is not None else maxima([])
    result.update(
        paths=len(paths),
        counts=len(set(map(counts, graphs))),
        orders=len({sewn(g, True) for g in graphs}),
        graphs=len({contour_key(*g) for g in graphs}),
        retained=int(
            bool(one) and any(a["actions"] == one[0]["actions"] for a in paths)
        ),
    )
    return result


def summarize(rows):
    table, tests = [], []
    parts = list(groups(rows))
    for flag in ("new_exact", "new_runs", "new_panels", "new_order"):
        subset = [
            r
            for r in rows
            if (r["novel"] if flag == "new_order" else r["group"] == flag)
        ]
        if subset:
            parts.append((flag, subset))
    for tag, g in parts:
        for m in METHODS:
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(g),
                    **{k: sum(r[m][k] for r in g) for k in METRICS},
                    **{k: sum(r[k] for r in g) for k in DIVERSITY},
                }
            )
        for a, b in PAIRINGS:
            diff = np.array([[r[a][k] - r[b][k] for k in METRICS] for r in g])
            for k, d, ci in zip(METRICS, diff.T, interval(diff), strict=True):
                tests.append(effect(tag, a, b, k, d, ci))
    return {"summary.csv": table, "pairs.csv": tests}


def run(paired, refs, beam, out, first):
    part = "first" if first else "all"
    meta, data = archive(beam, part)
    if meta["paired"] != digest(
        paired / "paired.json"
    ) or not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Mismatched inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_sewn_order",
                    "audit_stitch_novelty",
                    "beam_prefix",
                    "direct_gather_mode",
                    "score_anonymous_beam",
                    "score_coupled_images",
                    "score_joint_runs",
                    "solve_shared_lengths",
                    "stitch_topology",
                    "summarize_visual_mates",
                )
            ),
            "pred": digest(beam / "protocol.json"),
            "paired": meta["paired"],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(beam / part / "done.json")},
    )
    lut, ids, orders = index(paired)
    rows = []
    seals = {}
    for item, ref in zip(data, cohort(paired, refs)[: len(data)], strict=True):
        if ref["design_id"] in ids:
            raise ValueError("Training overlap")
        t = structure(json.loads(ref["geometry_text"]))
        label = support(lut.seen(lut.keys(t)))
        novel = int(sewn(t, True) not in orders)
        row = {
            "source": stamp,
            "rank": item["rank"],
            "group": label,
            "unseen": int(label != "seen"),
            "novel": novel,
            **evaluate(item, t),
        }
        f = out / f"case_{len(rows) + 1:03d}.json"
        record_json(f, row)
        seals[f.name] = digest(f)
        rows.append(row)
    if not first and any(
        sum(r["prefix"][k] for r in rows) != v
        for k, v in (("valid", 498), ("stitches", 281), ("exact", 166))
    ):
        raise ValueError("Greedy topology mismatch")
    finish(out, part, seals, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "beam", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
