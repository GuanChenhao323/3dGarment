"""Freeze real-generator inputs for the counterbalanced endpoint challenge."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate_contextual_seam_lengths import selected_rows
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples
from sewable.gen.schema import _emit
from test_endpoint_orientation import key, measured, move_vertex


def run(a):
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    ids = json.loads((a.study / "protocol.json").read_text())["ids"]
    records = selected_rows(a.clean, None, set(ids))
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []
    manifest = []
    for rid in ids:
        r = records[rid]
        source = json.loads(r["geometry_text"])
        target = r["messages"][-1]["content"][0]["text"]
        clean, graph = decode(target, r["geometry_text"])
        trace = json.loads(
            (
                a.study / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
            ).read_text()
        )
        for trial in [None, *trace["rows"]]:
            if trial and "skip" in trial:
                continue
            geo = copy.deepcopy(source)
            kind, tip = (
                (trial["kind"], trial["tip"]) if trial else ("clean", "identity")
            )
            if trial:
                sign = 1 if key(rid, kind, "damage")[1] % 2 else -1
                geo = move_vertex(geo, trial["side"], tip, 8 * sign)
            raw, _ = decode(target, json.dumps(geo))
            measured(raw, geo)
            representation = _emit(geo)
            check, _ = decode(target, representation)
            np.testing.assert_allclose(samples(check), samples(raw), atol=1e-7, rtol=0)
            if trial:
                valid, _ = valid_seams(check, graph)
                seam = tuple(map(tuple, trial["pair"]))
                mae = float(
                    np.linalg.norm(samples(check) - samples(clean), axis=1).mean()
                )
                if (
                    abs(mae - trial["raw_mae"]) > 1e-8
                    or (seam not in valid) != trial["failed"]
                ):
                    raise ValueError(
                        "Challenge geometry differs from scored comparator"
                    )
            row = copy.deepcopy(r)
            opaque = key(rid, kind, tip, "record").hex()[:24]
            row["garment_id"] = opaque
            row["id"] = opaque + ":geo2con"
            row["geometry_text"] = representation
            parts = [
                c
                for m in row["messages"]
                if m["role"] == "user"
                for c in m["content"]
                if c["type"] == "text" and r["geometry_text"] in c["text"]
            ]
            if len(parts) != 1 or parts[0]["text"].count(r["geometry_text"]) != 1:
                raise ValueError("Expected a single original geometry in the prompt")
            parts[0]["text"] = parts[0]["text"].replace(
                r["geometry_text"], representation
            )
            lines.append(json.dumps(row) + "\n")
            manifest.append(
                {
                    "id": row["id"],
                    "base": rid,
                    "kind": kind,
                    "tip": tip,
                    "geometry_sha256": hashlib.sha256(
                        representation.encode()
                    ).hexdigest(),
                }
            )
    content = "".join(lines).encode()
    dest = a.out / "inputs.jsonl"
    if dest.exists():
        if dest.read_bytes() != content:
            raise ValueError("Conflicting orientation input")
    else:
        with dest.open("xb") as stream:
            stream.write(content)
    if len({r["id"] for r in manifest}) != len(manifest):
        raise ValueError("Duplicate challenge identifier")
    record_json(
        a.out / "manifest.json",
        {"sha256": hashlib.sha256(content).hexdigest(), "records": manifest},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "clean", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
