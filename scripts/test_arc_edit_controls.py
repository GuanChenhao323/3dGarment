"""Isolate the station coordinate and donor amplitude precision on executable targets."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_subdivision_sleeve_edits import morph
from test_versioned_native_programs import render


def assess(a, item, rank, path):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Source program changed")
    a1 = render(gid, folder)
    subprocess.run(
        [
            sys.executable,
            Path(__file__).with_name("test_versioned_native_programs.py"),
            "render",
            gid,
            folder,
            path,
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
        },
        check=True,
    )
    a2 = read(path)
    if (
        (a1["scipy"], a2["scipy"]) != ("1.15.3", "1.14.1")
        or a1["header"] != a2["header"]
        or a1["numpy"] != a2["numpy"]
    ):
        raise ValueError("Source editions or two-byte signals changed")
    out = []
    for donor, source in ((a1, a2), (a2, a1)):
        for signal in ("exact", "quantized"):
            for coord in ("arc", "ordinal"):
                doc, status, residual = morph(
                    source["exact_repair"],
                    donor[signal + "_repair"],
                    donor[signal + "_edit"],
                    coord,
                )
                grade = metric(doc, source["exact_edit"])
                out.append(
                    {
                        "rank": rank,
                        "donor": donor["scipy"],
                        "signal": signal,
                        "coordinate": coord,
                        "output": int(doc is not None),
                        "status": status,
                        "pass": grade["full"],
                        "sleeve_mm": grade["sleeve_mm"],
                        "cap_mm": grade["cap_mm"],
                        "fit_mm": residual,
                    }
                )
    return out


def run(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "transfer": digest(
                Path(__file__).with_name("test_subdivision_sleeve_edits.py")
            ),
            "protocol": "exact restored source cut in the opposite edition; cross coordinates and exact/two-byte donor amplitudes; score only against directly rendered exact edit",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        result = a.out / f"r{rank:03d}.csv"
        if not result.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                atomic_table(result, assess(a, item, rank, Path(tmp) / "old.json"))
        rows.extend(table(result))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "overlay", "out"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
