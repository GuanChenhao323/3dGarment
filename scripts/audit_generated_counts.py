"""Header-only sensitivity control on the archived development cohort. Never rewrites source outputs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from audit_generated_correspondence import ARCHIVE
from predict_stitch_program import digest, record_json
from score_stitch_program import ERRORS, parse_output

from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import _unique, compact


def counted(text):
    obj = json.loads(text, object_pairs_hook=_unique)
    for name in ("panels", "stitches"):
        if not isinstance(obj[name], list) or type(obj["meta"]["n_" + name]) is not int:
            raise ValueError("Cannot replace missing or non-integral metadata")
        obj["meta"]["n_" + name] = len(obj[name])
    return compact(obj)


def acceptance(text):
    try:
        strict = parse_output(text, "geometry")[0]
    except ERRORS:
        strict = None
    if strict is not None:
        out, mode = strict, "strict"
    else:
        try:
            out = parse_output(counted(text), "geometry")[0]
        except ERRORS:
            return "rejected"
        mode = "counts_only"
    old = text_to_pattern(text)[0].to_json()
    new = out.to_json()
    if any(old[k] != new[k] for k in ("panels", "stitches")):
        raise ValueError("Different geometry or stitch addresses")
    return mode


def run(root, audit, out):
    archive = root / "pilot4b/geomonly/raw.jsonl"
    if digest(archive) != ARCHIVE:
        raise ValueError("Changed predictions")
    with (audit / "scores.csv").open() as f:
        ref = list(csv.DictReader(f))
    if [int(r["rank"]) for r in ref] != list(range(1, 454)):
        raise ValueError("Incomplete enrollment")
    with archive.open() as f:
        rows = [
            {"rank": int(r["rank"]), "acceptance": acceptance(x["text"])}
            for x, r in zip(map(json.loads, f), ref, strict=True)
        ]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "counts.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = dict(Counter(r["acceptance"] for r in rows))
    record_json(
        out / "protocol.json",
        {
            "command": digest(Path(__file__)),
            "archive": ARCHIVE,
            "scores": digest(audit / "scores.csv"),
            "summary": summary,
        },
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "audit", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.root, a.audit, a.out)
