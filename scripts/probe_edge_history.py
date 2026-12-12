"""Teacher-forced structural prediction using exact training prefixes, without image features."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from edge_program import encode
from predict_stitch_program import digest, read, record_json

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def history(plan):
    """No decision sees its own rule or the count of edges left in this row."""
    base = hashlib.blake2b(compact(plan["names"]).encode(), digest_size=16)
    marks = hashlib.blake2b(digest_size=16)
    live = 0
    for row in plan["links"]:
        for slot in [*row, None]:
            if slot is None:
                action = -5  # end boundary
            elif isinstance(slot, list):
                action = slot[0]
            else:
                action = slot
            yield base.digest(), marks.digest(), live, action
            base.update(f"{action},".encode())
            if action in (-4, -3, -2, -1):
                rule = slot[1]
                # Keep categorical type and side only. Never read a future label.
                marks.update(compact(0 if rule == 0 else rule[:2]).encode())
                live += 1
            elif action > 0:
                if action > live:
                    raise ValueError("Pointer out of range")
                live -= 1
    if live:
        raise ValueError("Unclosed seam")


def actions(row):
    return history(
        json.loads(encode(json.loads(target_of(row)), "program", "links_first"))
    )


def fit(rows):
    # A table per exact name and link prefix. Single-mark cells need no refinement.
    tables = defaultdict(dict)
    for r in rows:
        for prefix, marks, _, y in actions(r):
            cell = tables[prefix]
            if marks not in cell:
                cell[marks] = Counter()
            cell[marks][y] += 1
    return tables


def compare(tables, row):
    stats = Counter(
        {
            "events": 0,
            "covered": 0,
            "mixed": 0,
            "refined": 0,
            "changed": 0,
            "gain": 0,
            "harm": 0,
            "plain_hits": 0,
            "typed_hits": 0,
            "plain_bits": 0.0,
            "typed_bits": 0.0,
        }
    )
    for prefix, marks, live, y in actions(row):
        cell = tables.get(prefix, {})
        counts = Counter()
        for values in cell.values():
            counts.update(values)
        n = sum(counts.values())
        # End, four opener types, free, and each active closure. Unit total prior mass.
        space = live + 6
        q = (counts[y] + 1.0 / space) / (n + 1)
        winner = max(counts, key=lambda v: (counts[v], -v)) if n else -5
        prediction = winner
        p = q
        stats["covered"] += int(bool(n))
        stats["mixed"] += int(len(cell) > 1)
        if len(cell) > 1 and marks in cell:
            stats["refined"] += 1
            typed = cell[marks]
            p = (typed[y] + 4 * q) / (sum(typed.values()) + 4)
            prediction = max(
                counts,
                key=lambda v: (typed[v] + 4 * (counts[v] + 1.0 / space) / (n + 1), -v),
            )
        stats["events"] += 1
        stats["plain_bits"] -= math.log2(q)
        stats["typed_bits"] -= math.log2(p)
        stats["plain_hits"] += int(winner == y)
        stats["typed_hits"] += int(prediction == y)
        stats["changed"] += int(winner != prediction)
        stats["gain"] += int(prediction == y != winner)
        stats["harm"] += int(winner == y != prediction)
    return dict(stats)


def summarize(rows):
    out = {}
    for tag, subset in (
        ("all", rows),
        ("seen", [x for x in rows if x.get("seen") == 1]),
        ("unseen", [x for x in rows if x.get("seen") == 0]),
    ):
        if not subset:
            continue
        total = Counter()
        for x in subset:
            total.update({k: v for k, v in x.items() if k not in ("rank", "seen")})
        d = np.asarray(
            [
                [
                    (x["plain_bits"] - x["typed_bits"]) / x["events"],
                    (x["typed_hits"] - x["plain_hits"]) / x["events"],
                ]
                for x in subset
            ]
        )
        means = d.mean(axis=0)
        rng = np.random.default_rng(1212)
        batches = np.concatenate(
            [
                d[rng.integers(0, len(d), size=(100, len(d)))].mean(axis=1)
                for _ in range(100)
            ]
        )
        ci = np.percentile(batches, [2.5, 97.5], axis=0)
        out[tag] = {
            "n": len(subset),
            "counts": dict(total),
            "affected": sum(x["changed"] > 0 for x in subset),
            "macro_bit_saving": float(means[0]),
            "macro_bit_ci": ci[:, 0].tolist(),
            "macro_hit_gain": float(means[1]),
            "macro_hit_ci": ci[:, 1].tolist(),
        }
    return out


def run(paired, out):
    schedule = read(paired / "paired.json")
    paths = [paired / f"program.{s}.jsonl" for s in ("train", "val")]
    for s, f in zip(("train", "val"), paths, strict=True):
        if digest(f) != schedule[s]["program"]["sha256"]:
            raise ValueError("Input changed")
    val_support = Path("reports/stitch_validation_support_500.csv")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "codec": digest(Path(__file__).with_name("edge_program.py")),
            "manifest": digest(paired / "paired.json"),
            "support": None if schedule["smoke"] else digest(val_support),
        },
    )

    def source(f, split):
        with f.open() as stream:
            for i, r in enumerate(map(json.loads, stream), 1):
                if r["split"] != split:
                    raise ValueError("Wrong split")
                if i % 2000 == 0:
                    print(split, i, flush=True)
                yield r
        if i != schedule["sizes"][split]:
            raise ValueError("Bad denominator")

    tables = fit(source(paths[0], "train"))
    rows = [
        dict(rank=i, **compare(tables, r))
        for i, r in enumerate(source(paths[1], "val"), 1)
    ]
    if not schedule["smoke"]:
        with val_support.open() as f:
            for r, x in zip(rows, csv.DictReader(f), strict=True):
                if r["rank"] != int(x["rank"]):
                    raise ValueError("Different rank")
                r["seen"] = int(x["exact"])
    with (out / "events.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    result = summarize(rows)
    record_json(out / "result.json", result)
    print(result["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
