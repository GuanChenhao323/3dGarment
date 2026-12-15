"""Freeze and apply trained address controls to both independent 8B drawings."""

import csv
import hashlib
import io
import json
from pathlib import Path

import score_stitch_program as score
from direct_gather_mode import finish
from fit_stitch_address_table import load
from grade_stitch_addresses import assess, replay, tables
from predict_stitch_program import collect, digest, read, record_json
from project_stitch_addresses import draw
from seam_fragments import signature

from sewable.gen.stitch_program import ARMS, compact

FIT = "9a35103acba205be91ea3994878b545a7554b2cfe0065a85e52d4599c1043e41"


def freeze(study):
    fit = study / "address_65cde9b2/fit"
    if digest(fit / "all/done.json") != FIT:
        raise ValueError("Changed 10k procedure and length tables")
    lookup = load(study / "paired", fit, "all")
    helpers = signature(
        (
            "paired_controls",
            "audit_harvest_eligibility",
            "fit_stitch_address_table",
            "project_stitch_addresses",
            "grade_stitch_addresses",
            "rematch_coupled_images",
            "score_rule_recovery",
            "score_coupled_images",
            "direct_gather_mode",
            "score_joint_runs",
            "summarize_visual_mates",
        )
    )
    return {"fit": FIT, "helpers": helpers}, lookup


def project(pred, inputs, proof, config, lookup, dest):
    # Only predicted strings and the training lookup enter the projector.
    texts = {}
    for j, a in enumerate(ARMS):
        spec, seq = collect(pred, a, inputs)
        if (
            spec != proof[a]
            or hashlib.sha256(compact(seq).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Changed responses")
        texts[a] = seq
    dest.mkdir(parents=True, exist_ok=True)
    record_json(
        dest / "protocol.json",
        {**config, "inputs": digest(pred / "inputs.json"), "texts": proof["texts"]},
    )
    files = {}
    for i, case in enumerate(inputs["cases"], 1):
        if case["rank"] != i:
            raise ValueError("Changed rank")
        drawings = {a: draw(texts[a][i - 1], a, lookup) for a in ARMS}
        name = f"case_{i:04d}.json"
        record_json(dest / name, json.loads(compact({"rank": i, "drawings": drawings})))
        files[name] = digest(dest / name)
    finish(dest, "all", files)
    return texts, digest(dest / "all/done.json")


def references(cases, split, refs):
    wanted = {v["garment_id"]: v for v in cases}
    found = {}
    with refs.open() as f:
        for r in map(json.loads, f):
            gid = r["garment_id"]
            if gid not in wanted:
                continue
            if (
                gid in found
                or r["split"] != split
                or any(r[k] != wanted[gid][k] for k in ("images", "design_id"))
            ):
                raise ValueError("Mismatched reference")
            found[gid] = r
    if len(found) != len(cases):
        raise ValueError("Incomplete independent references")
    return found


def evaluate(pred, inputs, refs, blind, out, texts, stamp):
    receipt = blind / "all/done.json"
    primary = pred / "grade"
    sealed = read(pred / "graded.json")
    cases = inputs["cases"]
    if (
        digest(receipt) != stamp
        or read(receipt)["source"] != digest(blind / "protocol.json")
        or read(blind / "protocol.json")["inputs"] != digest(pred / "inputs.json")
        or sealed["n"] != len(cases)
        or sealed["scores"] != digest(primary / "scores.csv")
        or sealed["protocol"] != digest(primary / "protocol.json")
        or read(primary / "protocol.json")["reference"] != digest(refs)
    ):
        raise ValueError("Unsealed projection or primary comparison")
    files = read(receipt)["files"]
    with (primary / "scores.csv").open(newline="") as f:
        by = {(int(r["rank"]), r["arm"], r["method"]): r for r in csv.DictReader(f)}
    if len(by) != 7 * len(cases) or len(files) != len(cases):
        raise ValueError("Missing contrast")
    truth = references(cases, inputs["split"], refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "projection": stamp,
            "scores": digest(pred / "graded.json"),
            "code": digest(Path(__file__)),
        },
    )
    rows = []
    saved = {}
    for case in cases:
        i = case["rank"]
        name = f"case_{i:04d}.json"
        item = read(blind / name)
        if digest(blind / name) != files[name] or item["rank"] != i:
            raise ValueError("Different projection")
        target = score.reference(truth[case["garment_id"]])
        results = {}
        evidence = {}
        for a in ARMS:
            values, evidence[a] = assess(
                texts[a][i - 1], a, item["drawings"][a], target
            )
            replay(values["equal"], by[i, a, "equal"])
            if a == "program":
                replay(values["emitted"], by[i, a, "predicted"])
            results.update({a + "_" + k: v for k, v in values.items()})
        record_json(
            out / name,
            json.loads(compact({"rank": i, "results": results, "proof": evidence})),
        )
        saved[name] = digest(out / name)
        rows.append(results)
    for name, data in tables(rows).items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        path = out / "all" / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            with path.open("xb") as f:
                f.write(buf.getvalue().encode())
        if path.read_bytes() != buf.getvalue().encode():
            raise ValueError("Aggregate drift")
        saved["all/" + name] = digest(path)
    record_json(
        out / "all/done.json", {"source": digest(out / "protocol.json"), "files": saved}
    )
    print("graded controls", len(rows), flush=True)
    return rows, by
