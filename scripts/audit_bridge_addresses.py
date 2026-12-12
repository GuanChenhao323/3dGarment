"""Audit the archived constraint-only vocabulary. Never repair or rescore a rejected response."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from summarize_visual_archive import rows
from summarize_visual_mates import write

from sewable.gen.stitch_program import _key, _unique, expand

FLAGS = ["invalid_json", "malformed", "wrong_count", "off_graph", "duplicate", "absent", "invalid_value", "address_issue", "count_and_value_ok", "address_only"]


def diagnose(text, stitches):
    counts = dict.fromkeys(FLAGS, 0)
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, TypeError):
        counts["invalid_json"] = 1
        return counts
    if not isinstance(obj, dict) or not isinstance(obj.get("constraints"), list):
        counts["malformed"] = 1
        return counts
    expected = {_key(*s[:2]) for s in stitches}
    if len(expected) != len(stitches):
        raise ValueError("Repeated source pair")
    observed = Counter()
    n = 0
    dummy = {
        "meta": {"n_panels": 0, "n_stitches": 1},
        "panels": [],
        "stitches": [[["x", 0], ["y", 0], 0]],
    }
    for op in obj["constraints"]:
        if not isinstance(op, list) or not op:
            counts["malformed"] = 1
            continue
        if op[0] not in ("seam_equal", "ease", "gather"):
            continue
        n += 1
        if len(op) != (3 if op[0] == "seam_equal" else 4):
            counts["malformed"] = 1
            continue
        try:
            observed[_key(op[1], op[2])] += 1
        except (ValueError, TypeError):
            counts["malformed"] = 1
        try:
            expand(dummy, [0 if op[0] == "seam_equal" else [op[0], 0, op[3]]])
        except (ValueError, TypeError, OverflowError):
            counts["invalid_value"] = 1
    counts["wrong_count"] = int(n != len(expected))
    counts["off_graph"] = int(bool(observed.keys() - expected))
    counts["duplicate"] = int(any(v > 1 for v in observed.values()))
    counts["absent"] = int(bool(expected - observed.keys()))
    counts["address_issue"] = int(
        any(counts[k] for k in ("off_graph", "duplicate", "absent"))
    )
    counts["count_and_value_ok"] = int(
        not any(counts[k] for k in ("wrong_count", "malformed", "invalid_value"))
    )
    counts["address_only"] = counts["address_issue"] * counts["count_and_value_ok"]
    return counts


def run(source, scores, out):
    meta = read(scores / "protocol.json")
    data = [r for r in rows(scores / "scores.csv") if r["arm"] == "predicted"]
    if [int(r["rank"]) for r in data] != list(range(1, 454)) or meta[
        "predictor"
    ] != digest(source / "protocol.json"):
        raise ValueError("Changed cohort")
    audit = []
    for i, (row, h) in enumerate(zip(data, meta["cases"], strict=True), 1):
        path = source / f"case_{i:03d}.json"
        if digest(path) != h:
            raise ValueError("Changed prediction")
        status = row["status"]
        if status in ("generation_rejected", "missing_reference"):
            continue
        item = read(path)
        trace = read(scores / f"trace_{i:03d}.json")
        if (
            item["rank"] != i
            or item["id"] != trace["id"]
            or status != ("schema_rejected" if trace["prediction_errors"] else "ok")
        ):
            raise ValueError("Incorrect outcome")
        stitches = json.loads(item["geometry_text"])["stitches"]
        if len(stitches) != int(row["n_pred"]):
            raise ValueError("Different prompt")
        audit.append(
            {"rank": i, "status": status, **diagnose(item["response"], stitches)}
        )
    table = []
    for status in ("ok", "schema_rejected"):
        block = [r for r in audit if r["status"] == status]
        table.append(
            {
                "status": status,
                "n": len(block),
                **{k: sum(r[k] for r in block) for k in FLAGS},
            }
        )
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "scores": digest(scores / "scores.csv"),
            "code": digest(Path(__file__)),
            "excluded": len(data) - len(audit),
        },
    )
    write(out / "audit.csv", audit)
    write(out / "summary.csv", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "scores", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
