"""Score a file-only public decoder on the registered, independently drawn sleeve lengths."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from decode_native_six_bit_file import receipt_hash
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_branch_native_budget import layouts
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")))


def audit_opens(trace, work, body):
    opened = set()
    for line in trace.read_text(errors="replace").splitlines():
        m = re.search(r"= [0-9]+<(/[^>]+)>$", line)
        if m and "O_DIRECTORY" not in line:
            path = Path(m.group(1)).resolve()
            opened.add(path)
    public = {
        body.resolve(),
        *(work / k for k in ("public.json", "receipt.json", "record.bin")),
    }
    if not public <= opened:
        raise ValueError("Trace did not identify every required public input")
    protected = (
        Path("/home/nvme04/datasets").resolve(),
        (Path.home() / "sim_outputs").resolve(),
        Path(__file__).resolve().parents[1] / "reports",
    )
    for path in opened - public:
        if path.is_relative_to(work):
            continue
        if any(path.is_relative_to(root) for root in protected):
            raise ValueError(f"Decoder opened an unexpected study file: {path}")
    return len(public)


def worker(a):
    training = table(a.training / "scores.csv")
    grid, _ = layouts(training, 0)
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    body = a.folder / (a.folder.name + "_body_measurements.yaml")
    if a.job == "prepare":
        doc = draft_design(a.gid, a.folder, settings(cfg, "both", grid[0]))
        write(a.work / "receipt.json", doc)
        for branch in (cfg, cfg["left"]):
            del branch["sleeve"]["connect_ruffle"]["v"]
        del cfg["left"]["sleeve"]["length"]["v"]
        write(
            a.work / "public.json",
            {
                "format": "joint-native-six-v1",
                "gid": a.gid,
                "design": cfg,
                "body_sha256": digest(body),
                "receipt_sha256": receipt_hash(doc),
                "interval": [grid[0], grid[-1]],
                "split": [layouts(training, ed)[1] for ed in range(2)],
            },
        )
        (a.work / "body.yaml").symlink_to(body.resolve())
        return
    rows = []
    for r in table(a.prior / "scores.csv"):
        if (
            r["method"] != "joint6"
            or int(r["edition"]) != a.edition
            or int(r["stratum"]) not in (2, 14)
        ):
            continue
        wire = a.work / "record.bin"
        wire.write_bytes(bytes([int(r["wire"])]))
        result = a.work / "result.json"
        if a.audit and {f.name for f in a.work.iterdir()} != {
            "body.yaml",
            "public.json",
            "receipt.json",
            "record.bin",
        }:
            raise ValueError(
                "Decoder working directory contains an unexpected prior input"
            )
        trace = a.work / "opens.trace"
        prefix = (
            [
                "strace",
                "-f",
                "-qq",
                "-y",
                "-e",
                "trace=open,openat,openat2",
                "-o",
                str(trace),
            ]
            if a.audit
            else []
        )
        subprocess.run(
            [
                *prefix,
                sys.executable,
                Path(__file__).with_name("decode_native_six_bit_file.py"),
                "public.json",
                "body.yaml",
                "receipt.json",
                "record.bin",
                result,
            ],
            cwd=a.work,
            check=True,
        )
        evidence = {}
        if a.audit:
            evidence["required_inputs_opened"] = audit_opens(trace, a.work, body)
            trace.unlink()
        got = read(result)
        result.unlink()
        if (got["edition"], got["side"], got["decoded_length"]) != (
            a.edition,
            r["side"],
            float(r["decoded_length"]),
        ):
            raise ValueError("Different decoded action")
        joint = True
        for stage, state in (("repair", r["side"]), ("edit", "edit_" + r["side"])):
            target = draft_design(
                a.gid, a.folder, settings(cfg, state, float(r["length"]))
            )
            flat, _, mm = score(got[stage], target)
            joint = joint and flat and mm is not None and mm <= 3
            if mm is None or abs(mm - float(r[stage + "_mm"])) > 1e-7:
                raise ValueError("Different saved-file discrepancy")
            rows.append(
                {
                    **evidence,
                    "edition": a.edition,
                    "stratum": r["stratum"],
                    "side": r["side"],
                    "wire": r["wire"],
                    "stage": stage,
                    "paper_pass": int(flat),
                    "placed_mm": mm,
                    "public_bytes": (a.work / "public.json").stat().st_size,
                }
            )
        if int(joint) != int(r["joint"]):
            raise ValueError("Changed paired result")
    if len(rows) != 8:
        raise ValueError("Incomplete per-edition replay")
    atomic_table(a.dest, rows)


def run(a):
    plan = a.cohort / "protocol.json"
    original = read(a.prior / "protocol.json")
    if (
        read(a.training / "protocol.json")["rank"] != 5
        or original["cohort"] != digest(plan)
        or original["training"] != digest(a.training / "scores.csv")
    ):
        raise ValueError("Different registered single-garment test")
    item = read(plan)["roster"][4]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed public template")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "audit_opens": a.audit,
            "code": digest(Path(__file__)),
            "receiver": digest(
                Path(__file__).with_name("decode_native_six_bit_file.py")
            ),
            "prior": digest(a.prior / "scores.csv"),
            "selection": "strata 2 and 14, both source editions and intended sides; independent decoder receives public manifest with hidden slots removed, body, damaged receipt and a one-byte record",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    rows = []
    with TemporaryDirectory(dir=a.out) as tmp:
        work = Path(tmp).resolve()
        dest = work / "scores.csv"
        for job, ed in (("prepare", 1), ("replay", 0), ("replay", 1)):
            env = os.environ.copy()
            if ed:
                env["PYTHONPATH"] = str(a.overlay) + os.pathsep + env["PYTHONPATH"]
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "worker",
                    job,
                    gid,
                    folder,
                    a.training,
                    a.prior,
                    work,
                    str(ed),
                    dest,
                    *(["--audit"] if a.audit else []),
                ],
                env=env,
                check=True,
            )
            if job == "replay":
                rows.extend(table(dest))
                dest.unlink()
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("trial")
    for name in ("data", "cohort", "training", "prior", "overlay", "out"):
        t.add_argument(name, type=Path)
    t.add_argument("--audit", action="store_true")
    w = sub.add_parser("worker")
    w.add_argument("job", choices=("prepare", "replay"))
    w.add_argument("gid")
    for name in ("folder", "training", "prior", "work"):
        w.add_argument(name, type=Path)
    w.add_argument("edition", type=int)
    w.add_argument("dest", type=Path)
    w.add_argument("--audit", action="store_true")
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        worker(a)
