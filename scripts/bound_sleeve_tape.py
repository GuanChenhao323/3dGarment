"""Bound a deterministic readout when distinct native edits give the same tape bin."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from edit_matched_cap_intents import read
from probe_cap_anchor_ambiguity import max_difference
from score_continuous_fullness_edits import editing_functions
from select_sleeve_tape import key


def valid(folder, i):
    record = read(folder / str(i) / "result.json")
    if record.get("failure"):
        return False
    drape = record["drape"]
    return bool(
        drape["static"]
        and drape["self_collisions"] == 0
        and drape["body_collisions"] == 0
    )


def compatible_bound(truths, conflicts):
    counts = Counter(truths)
    return max(
        sum(counts[r] for r in subset)
        for n in range(1, len(counts) + 1)
        for subset in combinations(sorted(counts), n)
        if not any(pair in conflicts for pair in combinations(subset, 2))
    )


def design(a, gid, cohort, rank, joined):
    _, target, _ = editing_functions(a, gid)
    levels = sorted({float(k[2]) for k in joined})
    conflicts = set()
    for lo, hi in combinations(levels, 2):
        if any(max_difference(target(lo * m), target(hi * m)) > 6 for m in (1.0, 1.1)):
            conflicts.add((lo, hi))
    sid = gid.split("__")[-1]
    clean_refs = all(
        valid(a.root / "candidates" / sid / action, i)
        for action in ("repair", "keep")
        for i in range(2)
    )
    bins = defaultdict(list)
    for k, rows in joined.items():
        r, i = float(k[2]), int(k[3])
        parent = (
            a.references / sid / ("plain" if r == 1.0 else "gather")
            if r in (1.0, 1.2)
            else a.fields / "targets" / sid / f"{r:.2f}"
        )
        clean = valid(parent, i)
        for name, row in rows.items():
            reading = row["reading_mm"] if name == "selected" else row["tape_mm"]
            passed = int(row["joint"] if name == "selected" else row["draped_joint"])
            bins[name, reading].append((r, clean, passed))
    for (name, reading), items in bins.items():
        truths, clean, passed = zip(*items, strict=True)
        bound = compatible_bound(truths, conflicts)
        if sum(passed) > bound:
            raise ValueError("Observed method exceeds geometric ceiling")
        yield {
            "cohort": cohort,
            "design": rank,
            "cue": name,
            "reading_mm": reading,
            "levels": "/".join(str(v) for v in sorted(set(truths))),
            "observations": len(items),
            "joint": sum(passed),
            "upper_bound": bound,
            "valid_target": sum(clean),
            "valid_references": int(clean_refs),
            "valid_target_joint": sum(
                c * p for c, p in zip(clean, passed, strict=True)
            ),
        }


def load(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    out = {key(r): r for r in rows}
    if len(rows) != len(out):
        raise ValueError("Duplicate input")
    return out


def run(a):
    tables = {k: load(getattr(a, k)) for k in ("underarm", "outer", "selected")}
    keys = tables["selected"].keys()
    if any(t.keys() != keys for t in tables.values()):
        raise ValueError("Unpaired inputs")
    a.references = a.root / "references"
    used = set()
    consumed = set()
    for cohort, folder in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
        ("remaining", "midpoint_replication/fields"),
    ):
        a.fields = a.root / folder
        ids = (
            read(a.fields / "protocol.json")["cases"]
            if cohort != "remaining"
            else sorted(set(read(a.root / "images/summary.json")) - used)
        )
        used.update(ids)
        for rank, gid in enumerate(ids, 1):
            joined = {
                k: {name: t[k] for name, t in tables.items()}
                for k in keys
                if k[:2] == (cohort, str(rank))
            }
            if joined:
                consumed.update(joined)
                yield from design(a, gid, cohort, rank, joined)
    if consumed != keys:
        raise ValueError("Unregistered rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "underarm", "outer", "selected", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    rows = list(run(args))
    with args.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
