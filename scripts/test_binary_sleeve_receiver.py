"""Replay binary sleeve records through a separate traced receiver on both independent receipts."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from apply_sleeve_record import encode, leaves
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric


def receiver(
    work,
    gid,
    protected,
    measure_current=False,
    *,
    update_panel_origins=False,
    measure_left_length=False,
    length_update=False,
    remove_gathers=False,
):
    command = [
        sys.executable,
        str(Path(__file__).with_name("apply_sleeve_record.py").resolve()),
        "apply",
        "input.json",
        "current.yaml",
        "record.bin",
        "body.yaml",
        gid,
        "outputs",
    ]
    required = ["input.json", "current.yaml", "record.bin"]
    if length_update:
        command.extend(["--left-length-update", "length.bin"])
        required.append("length.bin")
    if remove_gathers:
        command.append("--remove-gathers")
    if measure_current:
        command.append("--measure-current")
    if measure_left_length:
        command.append("--measure-left-length")
    if update_panel_origins:
        command.append("--update-panel-origins")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    trace = work / "opens.log"
    subprocess.run(
        [
            "strace",
            "-qq",
            "-f",
            "-yy",
            "-s",
            "4096",
            "-e",
            "trace=open,openat,openat2",
            "-o",
            str(trace),
            *command,
        ],
        cwd=work,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    opened = set()
    with trace.open() as f:
        for line in f:
            hit = re.search(r"= \d+<(/[^>]+)>\s*$", line)
            if hit:
                opened.add(Path(hit[1]).resolve())
    for name in required:
        if (work / name).resolve() not in opened:
            raise ValueError("Incomplete trace of receiver reads")
    leaks = [p for p in opened if any(p.is_relative_to(root) for root in protected)]
    if leaks:
        raise ValueError("Receiver opened protected path: " + str(leaks[0]))
    return len(opened), (work / "body.yaml").resolve() in opened


def run(a):
    plan = read(a.study / "protocol.json")
    old = {
        (int(r["rank"]), r["arm"]): r
        for r in table(a.scores)
        if r["method"] == "fine_ruler"
    }
    measured = (
        {
            int(r["rank"]): r
            for r in table(a.measured_scores)
            if r["method"] == "measured" and r["arm"] == "mixed"
        }
        if a.measured_scores
        else {}
    )
    roster = plan["roster"]
    if a.measured_scores and set(measured) != set(range(1, len(roster) + 1)):
        raise ValueError("Incomplete measured-current scores")
    if set(old) != {
        (i, arm) for i in range(1, len(roster) + 1) for arm in ("plain", "full")
    }:
        raise ValueError("Unpaired original controls")
    a.out.mkdir(parents=True, exist_ok=True)
    scratch = Path.home() / "cache"
    scratch.mkdir(exist_ok=True)
    protected = [p.resolve() for p in (a.protected_data, a.protected_outputs)]
    if not a.data.resolve().is_relative_to(
        protected[0]
    ) or not a.study.resolve().is_relative_to(protected[1]):
        raise ValueError(
            "Protection roots do not include the reference data and experiments"
        )
    record_json(
        a.out / "protocol.json",
        dict(
            study=digest(a.study / "protocol.json"),
            controls=digest(a.scores),
            measured=digest(a.measured_scores) if a.measured_scores else None,
            receiver=digest(Path(__file__).with_name("apply_sleeve_record.py")),
            codec=digest(
                Path(__file__).resolve().parents[1] / "sewable/core/sleeve_record.py"
            ),
            script=digest(Path(__file__)),
            protected=list(map(str, protected)),
        ),
    )
    results = []
    for n, item in enumerate(roster[:1] if a.first else roster, 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            gid = item["gid"]
            folder = a.data.joinpath(*gid.split("__"))
            sid = folder.name
            cfg = folder / (sid + "_design_params.yaml")
            if digest(cfg) != item["design"]:
                raise ValueError("Wrong native template")
            d = load_yaml(cfg)["design"]
            packet = encode(read(folder / (sid + "_specification.json")), d)
            here = []
            arms = [("plain", (1.0, 1.0)), ("full", (1.4, 1.4))]
            if a.measured_scores:
                refs = measured[n]
                arms = [
                    (
                        "mixed",
                        tuple(float(refs[k]) for k in ("input_left", "input_right")),
                    )
                ]
            for arm, incoming in arms:
                source_record = old[n, "plain"]
                reference = measured[n] if a.measured_scores else old[n, arm]
                draft_input = (
                    tuple(
                        float(reference[k])
                        for k in ("estimated_left", "estimated_right")
                    )
                    if a.measured_scores
                    else incoming
                )
                action = prepare_actions(a.data, item, received=incoming)
                with TemporaryDirectory(dir=scratch) as temp:
                    work = Path(temp)
                    current = deepcopy(d)
                    for v, q in zip(leaves(current), incoming, strict=True):
                        if a.measured_scores:
                            del v["v"]
                        else:
                            v["v"] = q
                    (work / "current.yaml").write_text(
                        yaml.safe_dump({"design": current}, sort_keys=False)
                    )
                    (work / "input.json").write_text(
                        json.dumps(action.incoming, allow_nan=False)
                    )
                    (work / "record.bin").write_bytes(packet)
                    shutil.copyfile(
                        folder / (sid + "_body_measurements.yaml"), work / "body.yaml"
                    )
                    nfiles, body_read = receiver(
                        work, gid, protected, bool(a.measured_scores)
                    )
                    plan_q = tuple(
                        float(source_record[k]) for k in ("left_q", "right_q")
                    )
                    expect_body = plan_q != draft_input or any(
                        1 < value < hi
                        for value, (_, hi) in zip(plan_q, action.bounds, strict=True)
                    )
                    if body_read != expect_body:
                        raise ValueError(
                            "Unexpected body-file access for the planned CAD operation"
                        )
                    repair = metric(read(work / "outputs/repaired.json"), action.source)
                    edit = metric(read(work / "outputs/edited.json"), action.target)
                    data = dict(
                        repair=repair["full"],
                        edit=edit["full"],
                        repair_mm=repair["sleeve_mm"],
                        edit_mm=edit["sleeve_mm"],
                    )
                    if any(
                        abs(float(reference[k]) - v) > 1e-6 for k, v in data.items()
                    ):
                        raise ValueError(
                            "Independent receiver differs from registered action"
                        )
                    here.append(
                        dict(
                            rank=n,
                            source=item["mask"],
                            arm=arm,
                            record_bits=source_record["record_bits"],
                            wire_bytes=len(packet),
                            opened_paths=nfiles,
                            body_read=int(body_read),
                            protected_files_opened=0,
                            joint=repair["full"] * edit["full"],
                            **data,
                        )
                    )
            atomic_table(dest, here)
        results.extend(table(dest))
    if not a.first:
        atomic_table(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "study",
        "scores",
        "protected_data",
        "protected_outputs",
        "out",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument(
        "--measured-scores",
        type=Path,
        help="Trace recovery on mixed receipts with both current values withheld.",
    )
    run(p.parse_args())
