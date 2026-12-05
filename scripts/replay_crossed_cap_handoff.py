"""Replay the normal-direction ambiguity with and without supplemental control coordinates."""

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
    expected = {
        (r["source"], r["method"]): r
        for r in table(grade)
        if r["side"] == "left" and r["receipt"] == "published"
    }
    folder = a.data.joinpath(*item["gid"].split("__"))
    config = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    act = prepare_actions(a.data, item)
    start = act.draft(act.declared)
    end = act.draft(act.future(act.declared))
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
            "sources": ["published", "normal"],
            "receipt": "shared published cut; left front cap varies",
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
        extras = set()
        for name, source in (
            ("published", act.source),
            ("normal", change_balance(act.source, "left")),
        ):
            path = private / (name + ".json")
            path.write_text(json.dumps(source))
            target = relative(source, start, end)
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
                    extras.add(packet[3:])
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
        if len(prefixes) != 1 or len(extras) != 2:
            raise ValueError("Expected identical prefixes and distinct supplements")
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=lambda x: Path(x).resolve())
    run(p.parse_args())
