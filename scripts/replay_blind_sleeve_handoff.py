"""Replay two ambiguous receipts through separate author and receiver processes with audited file access."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_blind_mixed_cap_repair import flip_mask, records
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

CLI = Path(__file__).with_name("exchange_blind_sleeves.py").resolve()


def guarded_apply(data, body, private, argv):
    def audit(event, args):
        if event not in ("open", "os.listdir", "os.scandir") or not isinstance(
            args[0], (str, bytes, os.PathLike)
        ):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(private) or (path.is_relative_to(data) and path != body):
            raise RuntimeError(
                "Receiver opened an unauthorized research input: " + str(path)
            )
        if event == "open" and path == body:
            accesses.add(path)

    accesses = set()
    sys.addaudithook(audit)
    import runpy

    sys.argv = [str(CLI), *argv]
    runpy.run_path(str(CLI), run_name="__main__")
    if accesses != {body}:
        raise ValueError("Expected the public body as the sole shared dataset file")


def run(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if read(a.previous / "protocol.json")["plan"] != digest(plan):
        raise ValueError("Wrong displacement results")
    rank, item = next(
        (n, i) for n, i in enumerate(cohort["roster"], 1) if i["mask"] == "11"
    )
    folder = a.data.joinpath(*item["gid"].split("__"))
    cfg = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    old = {
        (x["history"], x["arm"]): x
        for x in table(a.previous / f"r{rank:03}.csv")
        if x["method"] == "measured_ratio"
    }
    act = prepare_actions(a.data, item, (1.0, 1.5))
    target_start = act.draft(act.declared)
    target_end = act.draft(act.future(act.declared))
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "rank": rank,
            "cli": digest(CLI),
            "replay": digest(Path(__file__)),
            "displacement": digest(a.previous / f"r{rank:03}.csv"),
            "shared_dataset_access": "receiver may open only this garment's body; sender documents forbidden",
        },
    )
    rows = []
    with TemporaryDirectory(dir=a.out) as temp:
        root = Path(temp)
        private = root / "sender"
        private.mkdir()
        shared = root / "shared.json"
        subprocess.run(
            [sys.executable, CLI, "shared", item["gid"], cfg, shared], check=True
        )
        common = root / "ambiguous.json"
        common.write_text(json.dumps(flip_mask(act.source, "01")))
        packets = []
        for history, arm in (("00", "right_shape"), ("11", "left_shape")):
            src = flip_mask(act.source, history)
            target = relative(src, target_start, target_end)
            auth = private / (history + ".json")
            auth.write_text(json.dumps(src))
            packet = root / (history + ".bin")
            subprocess.run([sys.executable, CLI, "pack", auth, cfg, packet], check=True)
            if (
                packet.read_bytes()
                != records(src, act.bounds, act.declared)["shape_offset"]
            ):
                raise ValueError("CLI and frozen packet differ")
            packets.append(packet.read_bytes())
            mixed = root / (history + "_mixed.json")
            mixed.write_text(
                json.dumps(flip_mask(act.incoming, "11" if history == "00" else "00"))
            )
            for receipt, condition in ((common, arm), (mixed, "both_amount_and_shape")):
                out = root / (history + condition)
                subprocess.run(
                    [
                        sys.executable,
                        Path(__file__).resolve(),
                        "guard",
                        a.data,
                        body,
                        private,
                        "apply",
                        receipt,
                        packet,
                        shared,
                        body,
                        out,
                    ],
                    check=True,
                )
                rp, ep = (
                    metric(read(out / "repair.json"), src),
                    metric(read(out / "edit.json"), target),
                )
                expected = old[history, condition]
                joint = int(rp["full"] and ep["full"])
                if (
                    joint != int(expected["joint"])
                    or max(
                        abs(rp["sleeve_mm"] - float(expected["repair_mm"])),
                        abs(ep["sleeve_mm"] - float(expected["edit_mm"])),
                    )
                    > 1e-7
                ):
                    raise ValueError("CLI endpoints differ from frozen score")
                rows.append(
                    {
                        "rank": rank,
                        "history": history,
                        "arm": condition,
                        "same_receipt_pair": int(receipt == common),
                        "bytes": packet.stat().st_size,
                        "dataset_files_opened": 1,
                        "joint": joint,
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                    }
                )
        if len(set(packets)) != 2:
            raise ValueError("Ambiguous pair needs distinguishable packets")
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "guard":
        guarded_apply(*(Path(x).resolve() for x in sys.argv[2:5]), sys.argv[5:])
    else:
        p = argparse.ArgumentParser(description=__doc__)
        for k in ("data", "cohort", "previous", "out"):
            p.add_argument(k, type=lambda s: Path(s).resolve())
        run(p.parse_args())
