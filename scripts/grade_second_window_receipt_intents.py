"""Score paired original, neutralized and full-sleeve prompts with the same archived rendering."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from audit_frozen_native_side_intents import SIDES, interpret, measure
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from run_chunked_validation import verified_predictions
from test_published_single_gather_edits import atomic_table
from transfer_sleeve_witnesses import cap_edges


def run(a):
    cohort = read(a.study / "protocol.json")
    anchors = {}
    result = []
    revisions = set()
    for arm, path in (("original", a.original), ("plain", a.plain), ("full", a.full)):
        records = path / "registered_records.jsonl"
        registry = read(path / "protocol.json")
        if (
            registry.get("receipt", "original") != arm
            or registry["cohort"] != digest(a.study / "protocol.json")
            or registry["records"] != digest(records)
        ):
            raise ValueError("Wrong receipt manifest")
        revisions.add(registry["clean"])
        rows = [json.loads(l) for l in records.read_text().splitlines()]
        preds = verified_predictions(
            path / "predictions/raw.jsonl", [r["id"] for r in rows]
        )
        for n, (row, pred, item) in enumerate(
            zip(rows, preds, cohort["roster"], strict=True), 1
        ):
            gid = item["gid"]
            if row["garment_id"] != gid or pred["garment_id"] != gid:
                raise ValueError("Wrong garment")
            raw = row["geometry_text"]
            if arm == "original":
                anchors[n] = row
            ref = anchors[n]
            if row["images"] != ref["images"] or not same_messages(row, ref):
                raise ValueError("Matched prompts changed beyond the geometry")
            same = raw == ref["geometry_text"]
            if arm == "plain" and item["mask"] == "00" and not same:
                raise ValueError("Intact plain input changed")
            g = json.loads(raw)
            roles = cap_edges(g)
            flags = [
                interpret(g, pred["text"], side, roles, float("inf"))[0]
                for side in SIDES
            ]
            readings = [measure(g, side, roles) for side in SIDES]
            methods = {
                "frozen": flags,
                "fine_ruler": [r[0] for r in readings],
                "ruler_3mm": [int(r[1] > 3) for r in readings],
            }
            for method, flags in methods.items():
                mask = "".join(str(v) if v is not None else "?" for v in flags)
                true = item["mask"]
                result.append(
                    dict(
                        rank=n,
                        arm=arm,
                        method=method,
                        source=true,
                        selected=mask,
                        unchanged_geometry=int(same),
                        complete=int("?" not in mask),
                        correct=int(mask == true),
                        false_gather=sum(
                            x == "0" and y == "1"
                            for x, y in zip(true, mask, strict=True)
                        ),
                        missed_gather=sum(
                            x == "1" and y == "0"
                            for x, y in zip(true, mask, strict=True)
                        ),
                        unknown=mask.count("?"),
                    )
                )
    if len(revisions) != 1:
        raise ValueError("Different frozen predictor")
    a.out.mkdir(exist_ok=True, parents=True)
    atomic_table(a.out / "scores.csv", result)
    summary = []
    for arm in ("original", "plain", "full"):
        for m in ("frozen", "fine_ruler", "ruler_3mm"):
            both = [r for r in result if r["arm"] == arm and r["method"] == m]
            summary.append(
                dict(
                    arm=arm,
                    method=m,
                    designs=len(both),
                    **{
                        k: sum(r[k] for r in both)
                        for k in (
                            "correct",
                            "complete",
                            "false_gather",
                            "missed_gather",
                            "unknown",
                        )
                    },
                )
            )
    atomic_table(a.out / "summary.csv", summary)


def same_messages(row, ref):
    messages = deepcopy(row["messages"])
    for m in messages:
        if m["role"] == "user":
            for block in m["content"]:
                if block.get("type") == "text":
                    block["text"] = block["text"].replace(
                        row["geometry_text"], ref["geometry_text"]
                    )
    return messages == ref["messages"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "original", "plain", "full", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
