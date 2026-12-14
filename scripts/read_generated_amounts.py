"""Apply the fixed-drawing amount ablation to sealed 8B generations."""

import argparse
import csv
import json
from pathlib import Path

from continue_generated_geometry import sha, verify
from decode_paired_development import checked_batch
from predict_stitch_program import batches, collect, digest, read
from read_paired_amounts import grade, run_cases
from score_stitch_program import reference

from sewable.gen.stitch_program import compact


def check_replay(a, row, original):
    keys = ["generation_rejected", "n_gt", "n_pred", "matched", "complete"]
    if original:
        keys.extend(
            ("moved", "repair", "harm", "t2", "strict", "t1_fail", "solver_failed")
        )
    for k in keys:
        v = (
            int(row["status"] == "generation_rejected")
            if k == "generation_rejected"
            else int(row[k])
        )
        if a[k] != v:
            raise ValueError(f"Changed {k} at rank {row['rank']}")
    if original and (
        not a[row["status"]]
        or any(a[k + "_ppm"] != round(float(row[k]) * 1e6) for k in ("f1", "iou"))
    ):
        raise ValueError("Different projected drawing")


def jobs(cases, left, right, refs, rows):
    ids = {c["garment_id"] for c in cases}
    with refs.open() as f:
        selected = [r for r in map(json.loads, f) if r["garment_id"] in ids]
    lookup = {r["garment_id"]: r for r in selected}
    if len(lookup) != len(cases) or len(selected) != len(cases):
        raise ValueError("Missing or duplicate reference")
    for i, (case, a, b) in enumerate(zip(cases, left, right, strict=True), 1):
        ref = lookup[case["garment_id"]]
        if (
            case["rank"] != i
            or ref["split"] != "val"
            or any(ref[k] != case[k] for k in ("images", "design_id"))
        ):
            raise ValueError("Reference mismatch")

        def compute(i=i, a=a, b=b, ref=ref):
            truth = reference(ref)
            scores = {}
            evidence = {}
            for arm, text in (("geometry", a), ("program", b)):
                seq, trace = grade(text, arm, truth)
                check_replay(seq["measured"], rows[i, arm, "raw"], False)
                if arm == "program":
                    check_replay(seq["original"], rows[i, arm, "predicted"], True)
                scores[arm], evidence[arm] = seq, trace
            return scores, evidence

        yield ref["design_id"], compute


def run(study, pred, refs, out, n, fits):
    short = fits is None
    if short and n != 8:
        raise ValueError("Pilot size")
    protocol, cases, left, _, _ = verify(study, pred, fits, short)
    manifest = read(pred / "inputs.json")
    spec, right = collect(pred, "program", manifest)
    source = []
    for group in batches(cases, spec["batch"]):
        path = pred / "program" / f"batch_{group[0]['rank']:04d}.json"
        checked_batch(group, "program", read(path))
        source.append(digest(path))
    if not short and read(pred / "graded.json")["batches"]["program"] != source:
        raise ValueError("Changed program batches")
    folder = (pred.parent if short else pred) / "grade"
    seal = read(folder / "protocol.json")
    if (
        seal["reference"] != digest(refs)
        or seal["texts"] != [sha(compact(x)) for x in (left, right)]
        or any(
            seal[a] != read(pred / a / "protocol.json") for a in ("geometry", "program")
        )
        or seal["score"] != digest(Path(__file__).with_name("score_stitch_program.py"))
        or seal["solver"]
        != digest(Path(__file__).with_name("solve_local_seam_graph.py"))
        or seal["transfer"] != digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Different original protocol")
    source_file = study / ("smoke" if short else "paired") / "geometry.val.jsonl"
    if digest(source_file) != manifest["source"]:
        raise ValueError("Different paired list")
    with source_file.open() as f:
        data = list(map(json.loads, f))
    if short:
        data = data[:8]
    if any(
        t["split"] != "val"
        or any(t[k] != c[k] for k in ("images", "garment_id", "design_id"))
        for c, t in zip(cases, data, strict=True)
    ):
        raise ValueError("Input mismatch")
    with (folder / "scores.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    rows = {(int(r["rank"]), r["arm"], r["method"]): r for r in records}
    if len(rows) != 7 * len(cases) or len(rows) != len(records):
        raise ValueError("Missing scores")
    protocol = {
        "driver": digest(Path(__file__)),
        "paired": protocol,
        "program_batches": source,
        "grade": digest(folder / "protocol.json"),
        "scores": digest(folder / "scores.csv"),
    }
    run_cases(out, protocol, jobs(cases, left, right, refs, rows), n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "pred", "refs", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--n", type=int, choices=(8, 500), default=8)
    parser.add_argument("--fits", type=Path)
    run(**vars(parser.parse_args()))
