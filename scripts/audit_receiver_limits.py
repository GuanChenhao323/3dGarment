"""Partition fixed-drawing failures by structural compatibility and reference solvability."""

import argparse
import json
from pathlib import Path

from audit_incomplete_structure import classify
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import write

STAGES = (
    "rejected",
    "missing",
    "extra",
    "incompatible",
    "unmatched",
    "blocked",
    "residual",
    "cut",
    "rematch",
    "rule",
    "verified",
)
GRAPHS = (
    "rejected",
    "missing_panels",
    "missing_wiring",
    "missing_connected",
    "extra_panels",
    "extra_wiring",
    "extra_connected",
    "incompatible",
    "multi",
    "free",
    "exact",
)


def stage(key, row):
    raw = row["raw"]
    v = row["scores"]["declared"]
    pred = row["scores"]["independent"]
    if not raw["valid"]:
        if key != "rejected" or not (
            v["generation_rejected"] and pred["generation_rejected"]
        ):
            raise ValueError("Invalid rejected path")
        return "rejected"
    if not raw["complete"]:
        if v["verified"] or pred["verified"]:
            raise ValueError("Incomplete verified drawing")
        if key in ("multi", "free", "exact"):
            return "unmatched"
        return key.split("_")[0]
    if key not in ("multi", "free", "exact"):
        raise ValueError("Impossible stitch count or wiring")
    if pred["verified"]:
        if not v["verified"] or not row["reference"]:
            raise ValueError("Cannot use nested partition")
        return "verified"
    if not row["reference"]:
        return "blocked"
    if not v["directed"]:
        return "residual"
    if not v["cut_directed"]:
        return "cut"
    if not v["verified"]:
        if v["stable_cut"]:
            raise ValueError("Additional T2 failure")
        return "rematch"
    return "rule"


def run(paired, refs, base, grade, out):
    cfg, bf = prior(base)
    meta, files = inputs(grade, "all", "replay_declared_receiver")
    baseline = read(grade / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["base"] != digest(base / "all/done.json")
        or cfg["paired"] != digest(paired / "paired.json")
        or baseline["privileged"] != "reference matched before projection"
    ):
        raise ValueError("Wrong replay")
    rows = []
    for i, ref in enumerate(cohort(paired, refs), 1):
        row = checked(grade, files, i)
        d = checked(base, bf, i)["independent"]["drawing"]
        if row["drawing"] != bf[f"case_{i:03d}.json"]:
            raise ValueError("Changed input")
        k = (
            "rejected"
            if d["status"] != "ok"
            else classify(
                structure(d["geometry"]), structure(json.loads(ref["geometry_text"]))
            )
        )
        rows.append(
            {
                "rank": i,
                "unseen": row["unseen"],
                "key": k,
                "stage": stage(k, row),
                "other": int(row["family"] == "other" and row["raw"]["complete"]),
            }
        )
    table = []
    for tag, g in groups(rows):
        for k in ("all", *GRAPHS):
            h = [r for r in g if k == "all" or r["key"] == k]
            counts = {s: sum(r["stage"] == s for r in h) for s in STAGES}
            if sum(counts.values()) != len(h):
                raise ValueError("Lost design")
            table.append({"support": tag, "graph": k, "n": len(h), **counts})
        h = [r for r in g if r["other"]]
        table.append(
            {
                "support": tag,
                "graph": "other",
                "n": len(h),
                **{s: sum(r["stage"] == s for r in h) for s in STAGES},
            }
        )
    if len(rows) != 500 or any(r["key"] not in GRAPHS for r in rows):
        raise ValueError("Cohort changed")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_incomplete_structure",
                    "stitch_topology",
                    "score_coupled_images",
                    "predict_inverse_gather",
                    "compare_vertex_transfer",
                    "solve_shared_lengths",
                    "draw_port_stream",
                )
            ),
            "replay": digest(grade / "all/done.json"),
            "refs": digest(refs),
        },
    )
    record_json(out / "rows.json", rows)
    write(out / "summary.csv", table)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "rows": digest(out / "rows.json"),
            "summary": digest(out / "summary.csv"),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "grade", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
