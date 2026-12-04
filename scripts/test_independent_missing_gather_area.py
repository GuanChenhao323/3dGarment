"""Replay the frozen area experiment on a separately enrolled test-manifest cohort."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from edit_matched_cap_intents import read
from infer_missing_unilateral_amount_from_area import evaluate
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table, one


def replicate(a, rank, item, example, scratch):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    sid = folder.name
    if digest(folder / (sid + "_design_params.yaml")) != item["design"]:
        raise ValueError("Enrolled design changed")
    opts = SimpleNamespace(dataset=a.data, edits=scratch, out=scratch, paired_strain=True)
    _, bank, _, cases = one(opts, rank, gid, example, [])
    case = cases[f"r{rank:03}_{item['side']}"]
    if not case["available"]:
        return [], "native_action_unavailable"
    control = next(r for r in bank if r["damage"] == item["side"] and r["mask"] == case["source"])
    hashes = {"source": case["source_digest"]}
    for name, ext in (("box", "_boxmesh.ply"), ("pose", "_sim.ply")):
        p = folder / (sid + ext)
        if not p.is_file():
            return [], "published_surface_unavailable"
        hashes[name] = digest(p)
    try:
        results = evaluate(opts, rank, gid, hashes, case, control, scratch)
    except ValueError as exc:
        if str(exc).startswith("Previously matched sleeve patch failed:"):
            return [], "sleeve_registration_unavailable"
        raise
    return results, "scored"


def run(a):
    enrollment = read(a.enrollment / "protocol.json")
    test = a.freeze / "sft.test.jsonl"
    if digest(test) != enrollment["manifests"]["test"]:
        raise ValueError("Frozen test manifest changed")
    items = enrollment["roster"][:1] if a.first else enrollment["roster"]
    gids = {item["gid"] for item in items}
    examples = {}
    with test.open() as f:
        for line in f:
            row = json.loads(line)
            if row["garment_id"] in gids:
                if row["garment_id"] in examples:
                    raise ValueError("Repeated test garment")
                examples[row["garment_id"]] = row
    if set(examples) != gids or not gids:
        raise ValueError("No complete enrolled cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {
        "enrollment": digest(a.enrollment / "protocol.json"),
        "runner": digest(Path(__file__)),
        "estimator": digest(Path(__file__).with_name("infer_missing_unilateral_amount_from_area.py")),
        "receipts": digest(Path(__file__).with_name("test_published_single_gather_edits.py")),
        "pilot": a.first,
    })
    scores, coverage = [], []
    for rank, item in enumerate(items, 1):
        status = a.out / f"r{rank:03}_status.json"
        result = a.out / f"r{rank:03}.csv"
        if not status.exists():
            with TemporaryDirectory(dir=a.out) as scratch:
                rows, reason = replicate(a, rank, item, examples[item["gid"]], Path(scratch))
            if rows:
                atomic_table(result, rows)
            record_json(status, {"rank": rank, "side": item["side"], "status": reason})
        row = read(status)
        coverage.append(row)
        if row["status"] == "scored":
            scores.extend(table(result))
        atomic_table(a.out / "coverage.csv", coverage)
        if scores:
            atomic_table(a.out / "scores.csv", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "data", "enrollment", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--first", action="store_true")
    run(parser.parse_args())
