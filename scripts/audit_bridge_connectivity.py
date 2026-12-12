"""Separate collisions already present in the stitch graph from new relation-address errors."""

import argparse
import json
from pathlib import Path

from audit_bridge_addresses import diagnose
from compare_bridge_outputs import compare
from predict_stitch_program import digest, read, record_json
from summarize_visual_archive import rows
from summarize_visual_mates import write

from sewable.gen.stitch_program import _key


def reuse(stitches):
    edges = [edge for s in stitches for edge in _key(*s[:2])]
    return len(edges) - len(set(edges))


def shared_gate(data, collisions):
    out = []
    for row in data:
        r = row.copy()
        if int(r["rank"]) in collisions:
            r.update(
                status="generation_rejected",
                t2="0",
                strict="0",
                iou="0",
                f1="0",
                cd_mm="",
                max_l1_mm="",
            )
            for k in (
                "repair",
                "harm",
                "gather_repair",
                "gather_harm",
                "moved",
                "checked",
            ):
                r[k] = "0"
        out.append(r)
    return out


def run(source, scores, audit, out):
    meta = read(scores / "protocol.json")
    data = rows(scores / "scores.csv")
    compare(data)
    address = rows(audit / "audit.csv")
    if digest(scores / "scores.csv") != read(audit / "protocol.json")["scores"]:
        raise ValueError("Changed scores")
    eligible = {
        int(r["rank"]): r["status"]
        for r in data
        if r["arm"] == "predicted" and r["status"] in ("ok", "schema_rejected")
    }
    if (
        len(address) != len(eligible)
        or {int(r["rank"]): r["status"] for r in address} != eligible
    ):
        raise ValueError("Incomplete audit")
    results = []
    collisions = set()
    for r in address:
        i = int(r["rank"])
        path = source / f"case_{i:03d}.json"
        if digest(path) != meta["cases"][i - 1]:
            raise ValueError("Changed case")
        item = read(path)
        stitches = json.loads(item["geometry_text"])["stitches"]
        diagnosis = diagnose(item["response"], stitches)
        if any(int(r[k]) != v for k, v in diagnosis.items()):
            raise ValueError("Changed error type")
        extra = reuse(stitches)
        if extra:
            collisions.add(i)
        results.append(
            {
                "rank": i,
                "status": r["status"],
                "reused": int(bool(extra)),
                "extra": extra,
                **diagnosis,
            }
        )
    groups = []
    for status in ("ok", "schema_rejected"):
        for reused in (0, 1):
            g = [r for r in results if r["status"] == status and r["reused"] == reused]
            groups.append(
                {
                    "status": status,
                    "reused": reused,
                    "n": len(g),
                    **{
                        k: sum(r[k] for r in g)
                        for k in (
                            "extra",
                            "invalid_json",
                            "wrong_count",
                            "address_issue",
                            "invalid_value",
                            "address_only",
                        )
                    },
                }
            )
    table, deltas = compare(shared_gate(data, collisions))
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scores": digest(scores / "scores.csv"),
            "address": digest(audit / "audit.csv"),
        },
    )
    write(out / "cases.csv", results)
    write(out / "connectivity.csv", groups)
    write(out / "gate.csv", table)
    write(out / "contrasts.csv", deltas)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "scores", "audit", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
