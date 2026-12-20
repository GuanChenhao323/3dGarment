"""Collect one directed gather vector per training design, before validation."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path

from audit_stitch_novelty import records
from fit_stitch_address_table import config
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from visual_gather_votes import PAIRING

from sewable.gen.train import target_of

PLAN = Path("docs/gather-vector.md")


def group(obj):
    panels = {p["name"]: p for p in obj["panels"]}
    groups = {}
    for pair, op in zip(obj["stitches"], obj["relations"], strict=True):
        if not op or op[0] != "gather":
            continue
        _, side, t = op
        a, b = pair[side], pair[1 - side]
        key = (a[0], b[0])
        d, r = [float(curve(panels[p], j).length()) for p, j in (a, b)]
        row = groups.setdefault(key, [*key, t, 0.0, 0.0, 0])
        if min(d, r) < 0 or not math.isfinite(d + r + t) or t < 1.1 or t != row[2]:
            raise ValueError("Inconsistent training pair")
        row[3] += d
        row[4] += r
        row[5] += 1
    return [groups[k] for k in sorted(groups)]


def load(data, root, first=False):
    path = root / "vector_fit" / ("first" if first else "all")
    src = path / "bank.json"
    proof = read(path / "done.json")
    if (
        proof["training"] != config(data)
        or proof["training"]["paired"] != PAIRING
        or proof["code"] != digest(Path(__file__))
        or proof["plan"] != digest(PLAN)
        or proof["hash"] != digest(src)
    ):
        raise ValueError("Training receipt mismatch")
    rows = read(src)
    if len(rows) != (128 if first else 10000) or len({k for k, _ in rows}) != len(rows):
        raise ValueError("Training size or repeated ID")
    return rows


def run(data, root, first):
    if not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private output required")
    cfg = config(data)
    if cfg["paired"] != PAIRING:
        raise ValueError("Cohort mismatch")
    rows = []
    for row in islice(records(data / "program.train.jsonl"), 128 if first else None):
        if row["split"] != "train":
            raise ValueError("Wrong split")
        rows.append([row["design_id"], group(json.loads(target_of(row)))])
    counts = [g[-1] for _, groups in rows for g in groups]
    stats = [len(rows), sum(counts), len(counts), sum(n > 1 for n in counts)]
    if not first and (
        stats != [10000, 55096, 46664, 4487] or rows[:128] != load(data, root, True)
    ):
        raise ValueError(f"Unexpected training counts or prefix {stats}")
    path = root / "vector_fit" / ("first" if first else "all")
    path.mkdir(parents=True, exist_ok=True)
    record_json(path / "bank.json", rows)
    record_json(
        path / "done.json",
        {
            "training": cfg,
            "code": digest(Path(__file__)),
            "plan": digest(PLAN),
            "hash": digest(path / "bank.json"),
            "counts": stats,
        },
    )
    if rows != load(data, root, first):
        raise ValueError("Round trip")
    print(stats, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
