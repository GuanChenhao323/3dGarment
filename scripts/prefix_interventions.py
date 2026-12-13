"""Count structural interventions and program content before independent pilot grading."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from predict_stitch_program import collect, digest, read

from sewable.gen.stitch_program import ARMS, expand


def describe(pred, audit):
    manifest = read(pred / "inputs.json")
    meta = read(audit / "done.json")
    if (
        manifest["split"] != "val"
        or len(manifest["cases"]) != 8
        or meta["source"] != digest(audit / "protocol.json")
    ):
        raise ValueError("Different validation sample")
    rows = []
    for arm in ARMS:
        proof, texts = collect(pred, arm, manifest)
        if proof["batch"] != 2 or proof["audit"] != digest(audit / "done.json"):
            raise ValueError("Changed pilot")
        counts = Counter()
        for i, text in enumerate(texts):
            batch = read(pred / arm / f"batch_{i // 2 * 2 + 1:04d}.json")
            trace = batch["diagnostics"][i % 2]
            if bool(text) != trace["complete"]:
                raise ValueError("Incomplete record")
            for k, v in trace["changes"].items():
                kind = (
                    "address"
                    if k in ("a", "b")
                    else (
                        "relation"
                        if k in ("relations", "more_rule", "last_rule", "end")
                        else "other"
                    )
                )
                counts[kind] += v
            if not text:
                continue
            obj = json.loads(text)
            codes = obj.pop("relations", [])
            counts["accepted"] += 1
            counts["panels"] += len(obj["panels"])
            counts["edges"] += sum(len(p["edges"]) for p in obj["panels"])
            counts["stitches"] += len(obj["stitches"])
            if arm == "program":
                counts.update(o[0] for o in expand(obj, codes))
                counts["has_directed"] += int(any(codes))
        rows.append(
            {
                "method": arm,
                "n": 8,
                **{
                    k: counts[k]
                    for k in (
                        "accepted",
                        "panels",
                        "edges",
                        "stitches",
                        "seam_equal",
                        "gather",
                        "ease",
                        "has_directed",
                        "address",
                        "relation",
                        "other",
                    )
                },
            }
        )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pred", type=Path)
    ap.add_argument("audit", type=Path)
    args = ap.parse_args()
    table = describe(args.pred, args.audit)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
