"""Re-run the registered final generator on original papers of the second test window."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def run(a):
    reference = read(a.clean / "batch_protocol.json")
    cfg = read(a.clean / "summary.json")["config"]
    cohort = read(a.enrollment / "protocol.json")
    if digest(a.test) != cohort["manifests"]["test"]:
        raise ValueError("Wrong test manifest")
    by_id = {r["gid"]: None for r in cohort["roster"]}
    with a.test.open() as f:
        for line in f:
            row = json.loads(line)
            gid = row["garment_id"]
            if gid in by_id and row["task"] == "geo2con" and not row["compact_mirror"]:
                if by_id[gid] is not None:
                    raise ValueError("Duplicate clean input")
                by_id[gid] = line
    if not all(by_id.values()):
        raise ValueError("Missing clean input")
    a.out.mkdir(exist_ok=True, parents=True)
    records = a.out / "registered_records.jsonl"
    with TemporaryDirectory(dir=a.out) as td:
        tmp = Path(td) / "records"
        tmp.write_text("".join(by_id.values()))
        if records.exists() and digest(tmp) != digest(records):
            raise ValueError("Registered rows changed")
        tmp.replace(records)
    adapter = Path(reference["adapter"])
    if (
        digest(adapter / "adapter_model.safetensors") != reference["adapter_sha256"]
        or digest(adapter / "adapter_config.json") != reference["adapter_config_sha256"]
        or digest(a.repo / cfg) != reference["config_sha256"]
    ):
        raise ValueError("Model or configuration changed")
    record_json(
        a.out / "protocol.json",
        dict(
            clean=digest(a.clean / "batch_protocol.json"),
            cohort=digest(a.enrollment / "protocol.json"),
            records=digest(records),
            runner=digest(Path(__file__).with_name("run_chunked_validation.py")),
        ),
    )
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("run_chunked_validation.py")),
            "--repo",
            str(a.repo),
            "--adapter",
            str(adapter),
            "--records",
            str(records),
            "--records-sha256",
            digest(records),
            "--expected-rev",
            reference["revision"],
            "--config",
            cfg,
            "--limit",
            str(len(by_id)),
            "--batch-size",
            str(reference["batch_size"]),
            "--out",
            str(a.out / "predictions"),
        ],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("test", "enrollment", "clean", "repo", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
