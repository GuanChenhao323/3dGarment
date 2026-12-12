"""Validation-only ablation of redundant metadata. Never complete or remove a list item."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from predict_stitch_program import collect, digest, read, record_json
from score_stitch_program import ERRORS, assess, reference
from summarize_visual_mates import write

from sewable.gen.stitch_program import ARMS, _unique, compact
from sewable.gen.train import target_of


def recount(text):
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
        if not isinstance(obj["meta"], dict) or not all(
            isinstance(obj[k], list) for k in ("panels", "stitches")
        ):
            return text, 0
        changed = False
        for k in ("panels", "stitches"):
            field = "n_" + k
            if field not in obj["meta"]:
                return text, 0
            if obj["meta"][field] != len(obj[k]):
                changed = True
                obj["meta"][field] = len(obj[k])
        return (compact(obj), 1) if changed else (text, 0)
    except ERRORS:
        return text, 0


def prefix(text):
    # Count only contiguous, fully emitted coordinate pairs in the first vertex list.
    m = re.search(r'"verts"\s*:\s*\[', text)
    if not m:
        return 0, 0, 0
    decoder = json.JSONDecoder()
    values = []
    pos = m.end()
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos == len(text) or text[pos] == "]":
            break
        try:
            xy, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        if (
            not isinstance(xy, list)
            or len(xy) != 2
            or not all(type(x) in (int, float) for x in xy)
        ):
            break
        values.append(tuple(xy))
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos == len(text) or text[pos] != ",":
            break
        pos += 1
    return len(values), len(set(values)), int(pos == len(text) or text[pos] != "]")


def audit(study, refs, out):
    work = study / "validation8"
    score = study / "score_validation8"
    train = study / "smoke/geometry.train.jsonl"
    paired = study / "smoke/paired.json"
    inputs = read(work / "inputs.json")
    cfg = read(score / "protocol.json")
    if (
        inputs["split"] != "val"
        or [c["rank"] for c in inputs["cases"]] != list(range(1, 9))
        or inputs["paired"] != digest(paired)
        or read(paired)["train"]["geometry"]["sha256"] != digest(train)
        or cfg["reference"] != digest(refs)
        or cfg["score"] != digest(Path(__file__).with_name("score_stitch_program.py"))
        or cfg["solver"]
        != digest(Path(__file__).with_name("solve_local_seam_graph.py"))
        or cfg["transfer"] != digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Unexpected pilot or implementation")
    with train.open() as f:
        training = list(map(json.loads, f))
    if len(training) != 128 or any(x["split"] != "train" for x in training):
        raise ValueError("Unexpected training split")
    largest = max(
        len(p["verts"]) for r in training for p in json.loads(target_of(r))["panels"]
    )
    with (score / "scores.csv").open() as f:
        archive = list(csv.DictReader(f))
    proposals = []
    for idx, arm in enumerate(ARMS):
        protocol, outputs = collect(work, arm, inputs)
        if (
            cfg[arm] != protocol
            or cfg["texts"][idx]
            != hashlib.sha256(compact(outputs).encode()).hexdigest()
        ):
            raise ValueError("Changed raw generations")
        for case, text in zip(inputs["cases"], outputs, strict=True):
            derived, changed = recount(text)
            count, distinct, opened = prefix(text)
            proposals.append((case, arm, derived, changed, count, distinct, opened))
    wanted = {c["garment_id"] for c in inputs["cases"]}
    with refs.open() as f:
        subset = [r for r in map(json.loads, f) if r["garment_id"] in wanted]
    truth = {r["garment_id"]: r for r in subset}
    if len(subset) != len(truth) or set(truth) != wanted:
        raise ValueError("Missing or duplicate reference")
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "study": digest(score / "protocol.json"),
            "source": digest(score / "scores.csv"),
            "train": digest(train),
            "codec": digest(Path("sewable/gen/stitch_program.py")),
        },
    )
    details = []
    for c, arm, text, changed, count, distinct, opened in proposals:
        rank = c["rank"]
        ref = truth[c["garment_id"]]
        if ref["split"] != "val" or any(
            c[k] != ref[k] for k in ("design_id", "images")
        ):
            raise ValueError("Unpaired image")
        old = [r for r in archive if int(r["rank"]) == rank and r["arm"] == arm]
        if changed:
            new, trace = assess(rank, arm, text, *reference(ref))
            record_json(
                out / f"{arm}_{rank:04d}.json",
                json.loads(compact({"rows": new, "trace": trace})),
            )
        else:
            new = old
        for version, group in [("original", old), ("derived", new)]:
            method = "raw" if arm == "geometry" else "predicted"
            (row,) = [r for r in group if r["method"] == method]
            details.append(
                {
                    "arm": arm,
                    "version": version,
                    "rank": rank,
                    "edited": changed if version == "derived" else 0,
                    "opened": opened,
                    "pairs": count,
                    "distinct": distinct,
                    "above_train": int(count > largest),
                    "geometry_valid": int(row["status"] != "generation_rejected"),
                    "valid": int(row["status"] in ("ok", "no_match")),
                    "matched": int(row["status"] == "ok" and int(row["matched"]) > 0),
                    "complete": int(row["complete"]) * int(row["status"] == "ok"),
                    "t2": int(row["t2"]),
                    "strict": int(row["strict"]),
                }
            )
    totals = []
    for arm in ARMS:
        for version in ("original", "derived"):
            g = [x for x in details if (x["arm"], x["version"]) == (arm, version)]
            if len(g) != 8:
                raise ValueError("Lost pilot case")
            opened = [x for x in g if x["opened"]]
            totals.append(
                {
                    "arm": arm,
                    "version": version,
                    "n": len(g),
                    "max_train": largest,
                    "min_open": min((x["pairs"] for x in opened), default=0),
                    "max_open": max((x["pairs"] for x in opened), default=0),
                    "min_unique_open": min((x["distinct"] for x in opened), default=0),
                    **{
                        k: sum(x[k] for x in g)
                        for k in (
                            "edited",
                            "opened",
                            "above_train",
                            "geometry_valid",
                            "valid",
                            "matched",
                            "complete",
                            "t2",
                            "strict",
                        )
                    },
                }
            )
    write(out / "details.csv", details)
    write(out / "summary.csv", totals)
    print("complete", len(details))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "refs", "out"):
        p.add_argument(name, type=Path)
    audit(**vars(p.parse_args()))
