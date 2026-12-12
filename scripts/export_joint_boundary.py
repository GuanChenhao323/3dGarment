"""Publish the conditional branch for image-only drawing. No references or validation scores."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read, record_json


def run(graphs, variants, out):
    meta = read(variants / "protocol.json")
    cfg = read(graphs / "protocol.json")
    if (
        meta["inputs"] != digest(graphs / "protocol.json")
        or cfg["graphs"] != digest(graphs / "graphs.json")
        or meta["code"]
        != digest(Path(__file__).with_name("joint_boundary_partners.py"))
        or cfg["pilot"]
    ):
        raise ValueError("Invalid graph source")
    plans = read(graphs / "graphs.json")
    if len(plans) != 500:
        raise ValueError("Incomplete cohort")
    rows = []
    hashes = []
    for i, plan in enumerate(plans, 1):
        src = variants / f"case_{i:03d}.json"
        item = read(src)
        g = item["conditional"]
        if not i == plan["rank"] == item["rank"] or g["status"] not in (
            "ok",
            "empty",
            "search_failed",
        ):
            raise ValueError("Invalid checkpoint")
        hashes.append(digest(src))
        rows.append({**plan, "joint": g})
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "graphs.json", rows)
    record_json(
        out / "protocol.json",
        {
            "pilot": False,
            "fit": cfg["fit"],
            "original": meta["inputs"],
            "graphs": digest(out / "graphs.json"),
            "code": digest(Path(__file__)),
            "cases": hashes,
            "branch": "conditional",
            "variants": digest(variants / "protocol.json"),
        },
    )
    print("eligible", sum(r["joint"]["status"] == "ok" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("graphs", "variants", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
