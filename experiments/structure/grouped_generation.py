"""Re-estimate paired differences with whole target contours as sampling units."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from ordered_drawings import sew_key
from paired8_transfer import load_sources
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import contour_key, structure

from experiments.structure import evaluate_walk as base

SPEC = Path("docs/grouped-generation.md")
CONTROLS = (
    "program_equal",
    "program_procedure",
    "geometry_procedure",
    "geometry_equal",
)
TESTS = [("geometry_raw", "t2")] + [
    (a, k) for a in CONTROLS for k in ("t2", "strict", "verified", "joint")
]


def summary(rows):
    x = np.array([r["delta"] for r in rows], dtype=int)
    if x.shape != (500, len(TESTS)) or abs(x).max() > 1:
        raise ValueError("Nonbinary outcome or wrong population")
    published = {}
    for table, arm in (
        ("generation_contrasts", "program_predicted"),
        ("lookup_pairs", "program_emitted"),
    ):
        with Path("reports", "paired8_" + table + ".csv").open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                if r["support"] == "all" and r["method"] == arm:
                    published[r["control"], r["metric"]] = r
    records = []
    for key in ("contour", "sewn"):
        labels = [r[key] for r in rows]
        bounds = cluster(labels, x)
        for pair, col, t in zip(TESTS, x.T, bounds, strict=True):
            s = published[pair]
            gains, losses = int(sum(col > 0)), int(sum(col < 0))
            if (gains, losses, t["delta_ppm"]) != tuple(
                int(s[k]) for k in ("higher", "lower", "ppm")
            ):
                raise ValueError("Published comparison drift")
            records.append(
                {
                    "grouping": key,
                    "control": pair[0],
                    "metric": pair[1],
                    "n": len(rows),
                    "gains": gains,
                    "losses": losses,
                    **t,
                }
            )
    return {"groupgen_effects.csv": records}


def run(val, adr, root, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Pilot mismatch")
    out = root / "grouped_generation"
    out.mkdir(parents=True, exist_ok=True)
    hashes, source, raw, _, _, truth = load_sources(val, adr, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "inputs": hashes,
        "spec": digest(SPEC),
        "refs": digest(refs),
        "raw": digest(val / "grade/scores.csv"),
        "helpers": signature(
            (
                "cluster_plan_rules",
                "ordered_drawings",
                "stitch_topology",
                "paired8_transfer",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Source drift")
    if published:
        base.check(out, "all")
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        _, g, sig = source(i)
        z = g["results"]

        def diff(a, k, z=z, i=i):
            b = int(raw[i, "geometry"]["t2"]) if a == "geometry_raw" else z[a][k]
            return z["program_emitted"][k] - b

        shape = structure(json.loads(truth[i - 1]["geometry_text"]))

        def encode(v):
            return hashlib.sha256(repr(v).encode()).hexdigest()

        row = {
            "rank": i,
            "input": sig,
            "contour": encode(contour_key(*shape)),
            "sewn": encode(sew_key(shape)),
            "delta": [diff(a, k) for a, k in TESTS],
        }
        f = out / f"case_{i:03d}.json"
        if published or (not first and i <= 8):
            if row != read(f):
                raise ValueError("Record drift")
        else:
            record_json(f, row)
        files[f.name] = digest(f)
        rows.append(row)
    tables = {} if first else summary(rows)
    part = "first" if first else "all"
    if not published:
        finish(out, part, files, tables)
    for k, v in tables.items():
        f = out / part / k
        if (
            f.read_bytes() != render(v)
            or published
            and Path("reports", k).read_bytes() != render(v)
        ):
            raise ValueError("Aggregate drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "root", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
