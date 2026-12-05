"""Replay both received patterns through the sender and receiver command lines."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as read_table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric


def replay(data, item, rank, work, reference):
    gid = item["gid"]
    folder = data.joinpath(*gid.split("__"))
    cfg = folder / (folder.name + "_design_params.yaml")
    source = folder / (folder.name + "_specification.json")
    body = folder / (folder.name + "_body_measurements.yaml")
    cli = [sys.executable, str(Path(__file__).with_name("apply_sleeve_record.py"))]
    packet = work / "record.bin"
    subprocess.run(
        [
            *cli,
            "encode",
            source,
            cfg,
            packet,
            "--source-program",
            "--bilateral-bits",
            "7",
        ],
        check=True,
    )
    rows = []
    for arm, q in (("plain", 1.0), ("both_1.50", 1.5)):
        expected = reference[rank, arm]
        if packet.stat().st_size != int(expected["bytes"]):
            raise ValueError(f"Wire size mismatch on {rank}/{arm}")
        actions = prepare_actions(data, item, (q, q))
        incoming = work / "incoming.json"
        incoming.write_text(json.dumps(actions.incoming, allow_nan=False))
        cfg_in = load_yaml(cfg)
        design = cfg_in["design"]
        for section in (design, design["left"]):
            section["sleeve"]["connect_ruffle"]["v"] = q
        template = work / "received.yaml"
        template.write_text(yaml.safe_dump(cfg_in))
        output = work / arm
        subprocess.run(
            [*cli, "apply", incoming, template, packet, body, gid, output], check=True
        )
        for stage, key, target in (
            ("repaired", "repair", actions.source),
            ("edited", "edit", actions.target),
        ):
            score = metric(read(output / (stage + ".json")), target)
            if (
                int(expected[key]) != score["full"]
                or abs(float(expected[key + "_mm"]) - score["sleeve_mm"]) > 1e-7
            ):
                raise ValueError(f"Contour score mismatch on {rank}/{arm}/{stage}")
            if (
                key == "edit"
                and abs(float(expected["cap_mm"]) - score["cap_mm"]) > 1e-7
            ):
                raise ValueError(f"Cap score mismatch on {rank}/{arm}/{stage}")
            rows.append(
                {
                    "rank": rank,
                    "arm": arm,
                    "stage": stage,
                    "bytes": packet.stat().st_size,
                    "passed": score["full"],
                    "sleeve_mm": score["sleeve_mm"],
                    "cap_mm": score["cap_mm"],
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "scores", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("ranks", nargs="+", type=int)
    args = parser.parse_args()
    roster = read(args.cohort / "protocol.json")["roster"]
    if len(set(args.ranks)) != len(args.ranks) or not all(
        1 <= n <= len(roster) for n in args.ranks
    ):
        parser.error("Choose distinct ranks in the enrolled cohort")
    reference = {
        (int(r["rank"]), r["arm"]): r
        for r in read_table(args.scores)
        if r["method"] == "declared_parameters_7"
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank in args.ranks:
        with TemporaryDirectory(dir=args.out.parent) as t:
            rows.extend(replay(args.data, roster[rank - 1], rank, Path(t), reference))
    atomic_table(args.out, rows)
