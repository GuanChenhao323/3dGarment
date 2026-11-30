"""Prepare and grade the next 128 hash-ranked designs using only sparse-view predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from prepare_paired_replication import write_inputs
from test_frozen_seam_memory import read_view, sha
from test_rectangular_panel_repair import aggregate, evaluate


def prepare(root, output):
    official, _ = read_view(root / "clean", 500)
    sparse, _ = read_view(root / "sparse", 500)
    prior = json.loads((root / "paired_replication128/protocol.json").read_text())
    frozen = json.loads((root / "protocol.json").read_text())["val_sha256"]
    paths = [Path(m["records"]) for m in (official, sparse)]
    source_hash = [hashlib.sha256(), hashlib.sha256()]
    excluded = set()
    ranked = []
    with paths[0].open("rb") as clean, paths[1].open("rb") as damaged:
        for i, pair in enumerate(zip(clean, damaged, strict=True)):
            for h, line in zip(source_hash, pair):
                h.update(line)
            a, b = [json.loads(line) for line in pair]
            rid, design = a["id"], a["design_id"]
            if (rid, design, "val") != (b["id"], b["design_id"], b["split"]) or a[
                "split"
            ] != "val":
                raise ValueError("Paired input mismatch")
            if i < 500:
                if rid != official["ids"][i] or rid != sparse["ids"][i]:
                    raise ValueError("Frozen first block changed")
                excluded.add(design)
            elif design not in excluded and "__default_body__" in rid:
                rank = hashlib.sha256(
                    ("paired-seam-repair-v1/" + design).encode()
                ).digest()
                ranked.append((rank, rid, design))
    expected = [
        frozen["freeze_v2_len/sft.val.jsonl"],
        frozen["freeze_v2_sparse/sft.val.jsonl"],
    ]
    if [h.hexdigest() for h in source_hash] != expected:
        raise ValueError("Original frozen record digests changed")
    ranked.sort()
    if [r[1] for r in ranked[:128]] != prior["ids"] or len(
        {r[2] for r in ranked}
    ) != len(ranked):
        raise ValueError("The previous independent roster or design uniqueness changed")
    ids = [entry[1] for entry in ranked[128:256]]
    if len(ids) != 128:
        raise ValueError("Insufficient eligible designs")
    chosen = set(ids)
    output.mkdir(exist_ok=True, parents=True)
    for path, view in zip(paths, ("clean", "sparse")):
        with path.open("rb") as f:
            selected = {
                rid: line for line in f if (rid := json.loads(line)["id"]) in chosen
            }
        write_inputs(output / (view + ".jsonl"), b"".join(selected[rid] for rid in ids))
    protocol = dict(
        ids=ids,
        source_sha256=expected,
        rank_window=[129, 256],
        subsets={v: sha(output / (v + ".jsonl")) for v in ("clean", "sparse")},
        adapter=official["adapter_sha256"],
        revision=official["revision"],
        config=official["config_sha256"],
        evaluator=sha(Path(__file__).with_name("test_rectangular_panel_repair.py")),
        primary="Restored and newly damaged declared joins, including gathers, under the same rectangle editor. Report moved intact vertices and whole-outline change.",
    )
    write_inputs(
        output / "protocol.json", (json.dumps(protocol, indent=2) + "\n").encode()
    )


def grade(study):
    protocol = json.loads((study / "protocol.json").read_text())
    meta, pred = read_view(study / "pred_sparse", 128)
    if (
        meta["ids"],
        meta["adapter_sha256"],
        meta["config_sha256"],
        meta["revision"],
    ) != (
        protocol["ids"],
        protocol["adapter"],
        protocol["config"],
        protocol["revision"],
    ):
        raise ValueError("Predictor conditions differ from the preregistration")
    if any(
        sha(study / (v + ".jsonl")) != protocol["subsets"][v]
        for v in ("clean", "sparse")
    ):
        raise ValueError("Input records changed")
    if (
        sha(Path(__file__).with_name("test_rectangular_panel_repair.py"))
        != protocol["evaluator"]
    ):
        raise ValueError("Registered evaluator changed")
    rows = []
    with (study / "clean.jsonl").open() as c, (study / "sparse.jsonl").open() as d:
        for rid, p in zip(protocol["ids"], pred, strict=True):
            cr, dr = json.loads(next(c)), json.loads(next(d))
            if cr["id"] != rid or dr["id"] != rid:
                raise ValueError("Records out of order")
            # All source records used by these arms depend on geometry alone.
            rows.append(evaluate(cr, dr, {"text": "{}"}, p, controls=True))
    summary = list(aggregate("fresh128", rows))
    with (study / "aggregate.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "grade"))
    parser.add_argument("study", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.root is None:
            parser.error("prepare requires --root")
        prepare(args.root, args.study)
    else:
        grade(args.study)
