"""Compare supervision and prediction on sealed development outcomes."""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read, record_json

from experiments.structure import audit_reader_paths as audit

GROUPS = "5078bbd459ab23be96106677bae78b22c257198267d6a077591dd14e6c39e25c"
OUTCOMES = ("t2", "strict", "verified", "joint")
PAIRINGS = (
    ("program_emitted", "program_length"),
    ("program_emitted", "program_procedure"),
    ("program_emitted", "program_equal"),
    *(
        (a + "_procedure", a + "_" + b)
        for a in ("program", "geometry")
        for b in ("length", "equal")
    ),
)


def profiles(rows):
    joint, labels = [], []
    for metric in OUTCOMES:
        programs = Counter(
            tuple(
                r["program_" + k][metric]
                for k in ("equal", "length", "procedure", "emitted")
            )
            for r in rows
        )
        changes = Counter(
            tuple(
                r[a + "_procedure"][metric] - r[a + "_length"][metric]
                for a in ("geometry", "program")
            )
            for r in rows
        )
        for bits in itertools.product((0, 1), repeat=4):
            joint.append(
                {
                    "metric": metric,
                    "equal": bits[0],
                    "length": bits[1],
                    "procedure": bits[2],
                    "emitted": bits[3],
                    "n": programs[bits],
                }
            )
        for x, y in itertools.product((-1, 0, 1), repeat=2):
            labels.append(
                {"metric": metric, "geometry": x, "program": y, "n": changes[x, y]}
            )
        if sum(t["n"] for t in joint if t["metric"] == metric) != len(rows) or sum(
            t["n"] for t in labels if t["metric"] == metric
        ) != len(rows):
            raise ValueError("Nonbinary outcome")
    return joint, labels


def run(grade, root, published):
    require = audit.require
    require(root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()))
    old = root / "grouped_generation"
    require(
        digest(old / "all/done.json") == GROUPS
        and digest(grade / "all/done.json") == audit.VALID
    )
    audit.seal(old, 500, 3, ("all/groupgen_effects.csv",))
    audit.seal(grade, 500, 3, ("all/scores.csv", "all/pairs.csv"))
    require(read(old / "protocol.json")["inputs"]["grade8"] == audit.VALID)
    files = read(grade / "all/done.json")["files"]
    groups = []
    rows = []
    for rank in range(1, 501):
        name = f"case_{rank:03d}.json"
        g = read(old / name)
        row = read(grade / name)
        require(
            g["rank"] == row["rank"] == rank and g["input"]["grade8"] == files[name]
        )
        groups.append(g)
        rows.append(row["results"])
    program, changes = profiles(rows)
    results = []
    order = [(a, b, m) for a, b in PAIRINGS for m in OUTCOMES]
    delta = np.asarray(
        [[r[a][m] - r[b][m] for a, b, m in order] for r in rows], dtype=int
    )
    for key, n in (("contour", 325), ("sewn", 262)):
        stats = cluster([g[key] for g in groups], delta)
        for (a, b, m), v, s in zip(order, delta.T, stats, strict=True):
            require(s["groups"] == n)
            results.append(
                {
                    "grouping": key,
                    "method": a,
                    "control": b,
                    "metric": m,
                    "n": len(v),
                    "gains": int(sum(v > 0)),
                    "losses": int(sum(v < 0)),
                    **s,
                }
            )
    out = root / "paired_reader_profiles/all"
    if not published:
        out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, table in (
        ("reader_profiles.csv", program),
        ("label_changes.csv", changes),
        ("reader_groups.csv", results),
    ):
        f = out / name
        data = render(table)
        if not published and not f.exists():
            f.write_bytes(data)
        require(
            f.read_bytes() == data
            and (not published or data == Path("reports", name).read_bytes())
        )
        hashes[name] = digest(f)
    stamp = {
        "groups": GROUPS,
        "grade": audit.VALID,
        "outputs": hashes,
        "code": [
            digest(Path(p))
            for p in (
                __file__,
                audit.__file__,
                "docs/paired-reader-profiles.md",
                Path("scripts/cluster_plan_rules.py"),
            )
        ],
    }
    if not published:
        record_json(out / "done.json", stamp)
    require(read(out / "done.json") == stamp)
    print("development", len(rows), digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grade", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
