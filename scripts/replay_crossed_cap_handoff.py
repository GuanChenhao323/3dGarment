"""Replay two source histories on one published receipt in an isolated receiver."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from replay_blind_sleeve_handoff import CLI
from summarize_mixed_export_edits import read as table
from test_crossed_cap_controls import change_balance
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.previous / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Wrong crossed trial")
    rank, item = next(
        (n, i) for n, i in enumerate(read(plan)["roster"], 1) if i["mask"] == "11"
    )
    grade = a.previous / f"r{rank:03}.csv"
    received_name = "release" if a.native else "published"
    expected = {
        (r["source"], r["method"]): r
        for r in table(grade)
        if r["receipt"] == received_name and (a.native or r["side"] == "left")
    }
    folder = a.data.joinpath(*item["gid"].split("__"))
    config = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    act = prepare_actions(a.data, item)
    start = act.draft(act.declared)
    end = act.draft(act.future(act.declared))
    other_name, other = (
        ("redraft", start)
        if a.native
        else ("normal", change_balance(act.source, "left"))
    )
    guard = Path(__file__).with_name("replay_blind_sleeve_handoff.py").resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "grade": digest(grade),
            "cli": digest(CLI),
            "guard": digest(guard),
            "code": digest(Path(__file__)),
            "sources": [received_name, other_name],
            "receipt": "shared published cut",
        },
    )
    rows = []
    with TemporaryDirectory(dir=a.out) as tmp:
        root = Path(tmp)
        private = root / "sender"
        private.mkdir()
        shared = root / "shared.json"
        inc = root / "received.json"
        inc.write_text(json.dumps(act.source))
        subprocess.run(
            [sys.executable, CLI, "shared", item["gid"], config, shared], check=True
        )
        prefixes = set()
        extended = set()
        for name, source in ((received_name, act.source), (other_name, other)):
            path = private / (name + ".json")
            path.write_text(json.dumps(source))
            target = end if name == "redraft" else relative(source, start, end)
            for mode in ("shape_offset", "sparse_controls"):
                wire = root / (name + mode + ".bin")
                result = root / (name + mode)
                args = (
                    ["pack", path, config, wire]
                    if mode == "shape_offset"
                    else ["pack_controls", path, config, shared, body, wire]
                )
                subprocess.run([sys.executable, CLI, *args], check=True)
                subprocess.run(
                    [
                        sys.executable,
                        guard,
                        "guard",
                        a.data,
                        body,
                        private,
                        "apply",
                        inc,
                        wire,
                        shared,
                        body,
                        result,
                    ],
                    check=True,
                )
                packet = wire.read_bytes()
                prefixes.add(packet[:3])
                if mode == "sparse_controls":
                    extended.add(packet)
                rp, ep = (
                    metric(read(result / "repair.json"), source),
                    metric(read(result / "edit.json"), target),
                )
                old = expected[name, mode]
                joint = int(rp["full"] and ep["full"])
                if (
                    len(packet) != int(old["bytes"])
                    or joint != int(old["joint"])
                    or any(
                        abs(float(old[k]) - v) > 1e-7
                        for k, v in (
                            ("repair_mm", rp["sleeve_mm"]),
                            ("edit_mm", ep["sleeve_mm"]),
                        )
                    )
                ):
                    raise ValueError("Isolated receiver differs from frozen result")
                rows.append(
                    {
                        "rank": rank,
                        "source": name,
                        "method": mode,
                        "bytes": len(packet),
                        "joint": joint,
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                    }
                )
        counts = (1, 2)
        if a.native:
            counts = tuple(
                1 + int(expected[received_name, m]["distinct_messages"])
                for m in ("shape_offset", "sparse_controls")
            )
        if (len(prefixes), len(extended)) != counts:
            raise ValueError(
                "Isolated channel distinguishes different sources from the frozen comparison"
            )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=lambda x: Path(x).resolve())
    p.add_argument(
        "--native",
        action="store_true",
        help="Use the native redraft at declared settings as the second source",
    )
    run(p.parse_args())
