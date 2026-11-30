"""Replay the published CLI on the 53 native cut pairs, scoring serialized files."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from test_band_height_record import metrics
from test_waistband_height_edits import draft

from sewable.cli import main


def replay(roster, data, out):
    ids = [
        r["id"]
        for l in roster.read_text().splitlines()
        if "targets" in (r := json.loads(l))
    ]
    if len(set(ids)) != 53 or len(ids) != 53:
        raise ValueError("Changed native cohort")
    out.mkdir(parents=True, exist_ok=False)
    rows = defaultdict(list)
    for rid in ids:
        batch, shape, sid = rid.split(":")[0].split("__")
        folder = data / batch / shape / sid
        d = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
            "design"
        ]
        body_path = folder / (sid + "_body_measurements.yaml")
        body = BodyParameters(str(body_path))
        old = draft(d, body, sid, 0)
        with TemporaryDirectory(dir=out) as work:
            work = Path(work)
            src, record, received, exported = [
                work / x
                for x in ("source.json", "band.bin", "received.json", "output.json")
            ]
            src.write_text(json.dumps(old))
            if (
                main(["band-record", str(src), "-o", str(record)])
                or record.stat().st_size != 1
            ):
                raise ValueError("Incorrect on-disk record")
            src.unlink()
            for delta in (-10, -7.7, -2.3, 2.3, 7.7, 10):
                affected = draft(d, body, sid, delta)
                received.write_bytes((json.dumps(affected) + "\n").encode())
                for op in ("authorized", "substitution"):
                    argv = [
                        "band-receive",
                        str(received),
                        "--operation",
                        op,
                        "-o",
                        str(exported),
                    ]
                    if op == "substitution":
                        argv.extend(["--body", str(body_path), "--record", str(record)])
                    if main(argv):
                        raise ValueError("Receipt failed")
                    value = exported.read_bytes()
                    same = value == received.read_bytes()
                    if op == "authorized" and not same:
                        raise ValueError("Authorized file changed")
                    error = metrics(
                        json.loads(value), affected if op == "authorized" else old
                    )
                    rows[delta, op].append((*error, same))
                    exported.unlink()
    with (out / "aggregate.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "edit_mm",
                "operation",
                "designs",
                "record_bytes",
                "byte_identical_to_received",
                "max_outline_mm",
                "max_placement_mm",
                "within_halfmm",
            ]
        )
        for (delta, op), values in rows.items():
            outline, place, same = np.array(values).T
            writer.writerow(
                [
                    delta,
                    op,
                    len(values),
                    1,
                    int(same.sum()),
                    outline.max(),
                    place.max(),
                    int((np.maximum(outline, place) <= 0.5 + 1e-8).sum()),
                ]
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "data", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    replay(a.roster, a.data, a.out)
