"""Reopen archived records and repaired CAD outputs and compare with the in-memory experiment."""

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from fit_rectangle_seam_constraints import disk_editor
from measure_secondary_gather_edit import decode
from project_marked_rectangle import project_panels
from receive_rectangle_repair import IncompatibleRecord, main as command
from score_repair_geometry import samples
from test_seams_after_coordinate_repair import assess, manifests
from sewable.core.pattern import Pattern
from sewable.gen.schema import text_to_pattern


def run(root, study, out, cohort, limit):
    ids, preds, paths = manifests(root, study, cohort)
    out.mkdir(exist_ok=False, parents=True)
    totals = {k: Counter() for k in ("routed", "fit")}
    peaks = Counter()
    with (
        paths[0].open() as c,
        paths[1].open() as d,
        tempfile.TemporaryDirectory(dir=out) as tmp,
    ):
        tmp = Path(tmp)
        for pos, (rid, pred) in enumerate(zip(ids, preds, strict=True), 1):
            cr, dr = json.loads(next(c)), json.loads(next(d))
            if not cr["id"] == rid == dr["id"]:
                raise ValueError("Unmatched receipt")
            design = cr["design_id"]
            src, raw, rec, pr, output = [
                tmp / n
                for n in (
                    "source.json",
                    "receipt.json",
                    "record.bin",
                    "prediction.json",
                    "repaired.json",
                )
            ]
            src.write_text(cr["geometry_text"])
            raw.write_text(dr["geometry_text"])
            pr.write_text(pred["text"])
            info = command(["record", str(src), "--design", design, "-o", str(rec)])
            src.unlink()
            saved = {}
            for arm in totals:
                try:
                    meta = command(
                        [
                            "repair",
                            str(raw),
                            "--design",
                            design,
                            "--record",
                            str(rec),
                            "--prediction",
                            str(pr),
                            "--editor",
                            arm,
                            "-o",
                            str(output),
                        ]
                    )
                except IncompatibleRecord:
                    saved[arm] = None
                    continue
                saved[arm] = (meta, Pattern.from_json(json.loads(output.read_bytes())))
                output.unlink()
            if pos == 1:
                try:
                    command(
                        [
                            "repair",
                            str(raw),
                            "--design",
                            design + "-different",
                            "--record",
                            str(rec),
                            "--prediction",
                            str(pr),
                            "-o",
                            str(output),
                        ]
                    )
                except ValueError:
                    pass
                else:
                    raise ValueError("Accepted another design's record")
            for file in (rec, raw, pr):
                file.unlink()
            _, graph = decode(
                cr["messages"][-1]["content"][0]["text"], cr["geometry_text"]
            )
            gt = text_to_pattern("{}", geometry_text=cr["geometry_text"])[0]
            obs = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
            valid = valid_seams(gt, graph)[0]
            start = valid_seams(obs, graph)[0]
            single, projected = {}, {}
            baseline, _ = assess(cr, dr, pred, collect=single)
            assess(
                cr,
                dr,
                pred,
                editor=project_panels,
                other_editors={"fit": disk_editor()},
                collect=projected,
            )
            if len({value is None for value in saved.values()}) != 1:
                raise ValueError("Editors disagreed on archive compatibility")
            for arm, value in saved.items():
                if value is None:
                    # Retain the original input on rejection, contributing zero changes.
                    totals[arm].update(
                        designs=1,
                        rejected_records=1,
                        record_bytes=info["record_bytes"],
                        payload_bits=info["payload_bits"],
                    )
                    continue
                meta, disk = value
                expected = (
                    projected["fit"]
                    if arm == "fit"
                    else (single if meta["editor"] == "single" else projected)["v2"]
                )
                before = valid_seams(expected, graph)[0]
                after = valid_seams(disk, graph)[0]
                error = float(
                    np.max(np.linalg.norm(samples(disk) - samples(expected), axis=1))
                )
                if (
                    error > 0.0001
                    or meta["payload_bits"]
                    != baseline["stop"]["coordinate_bits"]
                    + baseline["stop"]["rectangle_bits"]
                ):
                    raise ValueError("Different record cost or reconstructed geometry")
                peaks[arm] = max(peaks[arm], error)
                totals[arm].update(
                    designs=1,
                    rejected_records=0,
                    record_bytes=info["record_bytes"],
                    payload_bits=meta["payload_bits"],
                    repaired_in_memory=len((valid - start) & before),
                    repaired_on_disk=len((valid - start) & after),
                    damaged_in_memory=len((valid & start) - before),
                    damaged_on_disk=len((valid & start) - after),
                    pass_to_fail_on_write=len((valid & before) - after),
                    fail_to_pass_on_write=len((valid & after) - before),
                )
            if pos == limit:
                break
    with (out / "aggregate.csv").open("x", newline="") as f:
        w = None
        for k, v in totals.items():
            row = dict(cohort=cohort, policy=k, **v, max_roundtrip_mm=peaks[k])
            if w is None:
                w = csv.DictWriter(f, list(row))
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "cohort", choices=["original", "broad", "replication", "fresh", "fresh-broad"]
    )
    for k in ("root", "study", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--limit", type=int)
    a = cli.parse_args()
    run(a.root, a.study, a.out, a.cohort, a.limit)
