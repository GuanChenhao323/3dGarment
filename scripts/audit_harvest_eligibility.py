"""Reconstruct the harvest screen independently of inference, after paired scoring."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_stitch_addresses import replay
from predict_stitch_program import digest, record_json

from sewable.core.constraints import ConstraintGraph
from sewable.core.pattern import Pattern
from sewable.harvest.consistency import check_consistency

VAL = (
    "c1adf8c7fcb8ddea5e200d93d77916fe4359067a3715bfd34af122c60d6a2a44",
    "5f4764f518cb42f1f19a81609cbc8f886b8313a49027f10ed0456245eafda671",
    "0a2fd0c0afad86e4d4e56a681da17b495060abbad2e2d63f53425cf9c027e5c6",
)
SEAMS = ("seam_equal", "ease", "gather")


def flags(report):
    if (
        report["tol_mm"] != 0.5
        or not report["structurally_valid"]
        or not report["n_stitches"]
    ):
        raise ValueError("Wrong harvest convention or invalid source")
    bad = {k for k, r in report["by_type"].items() if r["fail"]}
    if bool(bad) == report["all_pass"]:
        raise ValueError("Conflicting harvest status")
    return {
        "eligible": int(not bad),
        "seam_fail": int(bool(bad.intersection(SEAMS))),
        "other_fail": int(bool(bad.difference(SEAMS))),
        **{k: int(k in report["by_type"]) for k in SEAMS},
        **{k + "_fail": int(k in bad) for k in SEAMS},
        "stitches": report["n_stitches"],
    }


def harvest(root, cases, split):
    if split not in ("val", "test") or len(cases) != {"val": 500, "test": 2000}[split]:
        raise ValueError("Expected full fixed cohort")
    wanted = {v["design_id"]: v for v in cases}
    found = {}
    hashes = {}
    for j in range(3):
        p = root / "shards" / f"{split}-{j:05d}.jsonl"
        h = hashlib.sha256()
        with p.open("rb") as f:
            for line in f:
                h.update(line)
                r = json.loads(line)
                if r["split"] != split:
                    raise ValueError("Unexpected shard split")
                v = wanted.get(r["design_id"])
                if v is None:
                    continue
                if v["garment_id"] != r["id"] or v["rank"] in found:
                    raise ValueError("Ambiguous garment")
                ptn = Pattern.from_json(r["pattern"])
                graph = ConstraintGraph.from_json(r["constraints"])
                found[v["rank"]] = flags(check_consistency(ptn, graph, tol_mm=0.5))
        hashes[p.name] = h.hexdigest()
        if split == "val" and h.hexdigest() != VAL[j]:
            raise ValueError("Changed source")
    if set(found) != set(range(1, len(cases) + 1)):
        raise ValueError("Missing paired design")
    return found, hashes


def joined(shards, validation, lookup):
    from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked

    stamp = locked(validation / "graded.json", DEVELOPMENT)
    plan = locked(validation / "plan.json", PLAN)
    manifest = locked(validation / "inputs.json", plan["inputs"])
    cohort(manifest, "val", 500)
    root = validation / "grade"
    proof = locked(root / "protocol.json", stamp["protocol"])
    meta, files = inputs(lookup, "all", "grade_stitch_addresses")
    if (
        proof["reference"] != meta["refs"]
        or digest(root / "scores.csv") != stamp["scores"]
        or digest(lookup / "all/scores.csv")
        != digest(Path("reports/paired8_lookup_scores.csv"))
    ):
        raise ValueError("Unmatched scores")
    by_id, _ = harvest(shards, manifest["cases"], "val")
    with (root / "scores.csv").open(newline="") as f:
        primary = {
            (int(r["rank"]), r["arm"], r["method"]): r for r in csv.DictReader(f)
        }
    yield from compare(by_id, primary, lambda i: checked(lookup, files, i)["results"])


def compare(by_id, primary, get):
    for i, group in sorted(by_id.items()):
        methods = get(i)
        for arm, m, policy in (
            ("geometry", "equal", "geometry_equal"),
            ("program", "predicted", "program_emitted"),
            ("program", "equal", "program_equal"),
        ):
            replay(methods[policy], primary[i, arm, m])
        raw = primary[i, "geometry", "raw"]
        if int(raw["n_gt"]) != group["stitches"]:
            raise ValueError(
                "Source and scoring reference have different stitch counts"
            )
        yield (
            group,
            {
                "raw": int(raw["t2"]),
                "equal": methods["geometry_equal"]["t2"],
                "lookup": methods["geometry_procedure"]["t2"],
                "program": methods["program_emitted"]["t2"],
                "lookup_verified": methods["geometry_procedure"]["verified"],
                "program_verified": methods["program_emitted"]["verified"],
                "raw_reject": int(raw["status"] == "generation_rejected"),
                "program_reject": methods["program_emitted"]["generation_rejected"],
            },
        )


def sensitivity(root, out, inputs, reserve, controls, primary):
    # Called only after sealing both the primary endpoint and control scores.
    if inputs["split"] != "test" or len(controls) != 2000 or len(primary) != 14000:
        raise ValueError("Incomplete graded streams")
    proof = {
        "primary": digest(out / "primary.json"),
        "controls": digest(out / "controls_grade/all/done.json"),
        "splits": digest(root / "splits.json"),
        "code": digest(Path(__file__)),
    }
    if proof["splits"] != reserve["split_sha256"]:
        raise ValueError("Different official split")
    by_id, hashes = harvest(root, inputs["cases"], "test")
    measures = list(compare(by_id, primary, lambda i: controls[i - 1]))
    record_json(
        out / "harvest_sensitivity.json",
        {
            **proof,
            "shards": hashes,
            "by_rank": [by_id[i] for i in range(1, 2001)],
            "table": table(measures),
        },
    )


def table(items):
    rows = []
    for label, seq in (
        ("all", items),
        ("pass", [v for v in items if v[0]["eligible"]]),
        ("fail", [v for v in items if not v[0]["eligible"]]),
    ):
        row = {"support": label, "n": len(seq)}
        for j in (0, 1):
            row.update({k: sum(v[j][k] for v in seq) for k in items[0][j]})
        for k in ("raw", "equal", "lookup", "lookup_verified"):
            target = "program_verified" if k == "lookup_verified" else "program"
            d = [s[target] - s[k] for _, s in seq]
            row[k + "_gain"] = d.count(1)
            row[k + "_loss"] = d.count(-1)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shards", "validation", "lookup"):
        parser.add_argument(name, type=Path)
    rows = table(list(joined(**vars(parser.parse_args()))))
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
