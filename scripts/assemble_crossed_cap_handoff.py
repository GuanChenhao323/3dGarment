"""Follow the independent normal-direction ambiguity through the isolated editor and native drape."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from assemble_missed_mixed_gather import prepare_settings, simulate_routes, store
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
    c = read(plan)
    if c["positions"] != [1345, 1728] or read(a.replay / "protocol.json")[
        "cohort"
    ] != digest(plan):
        raise ValueError("Expected independent cohort replay")
    rank, item = next((n, i) for n, i in enumerate(c["roster"], 1) if i["mask"] == "11")
    expected = {
        r["method"]: r
        for r in table(a.replay / "scores.csv")
        if r["source"] == "normal" and int(r["rank"]) == rank
    }
    sample = a.data.joinpath(*item["gid"].split("__"))
    sim = prepare_settings(a, sample)
    design = sample / (sample.name + "_design_params.yaml")
    body = sample / (sample.name + "_body_measurements.yaml")
    act = prepare_actions(a.data, item)
    source = change_balance(act.source, "left")
    target = relative(
        source, act.draft(act.declared), act.draft(act.future(act.declared))
    )
    routes = []
    with TemporaryDirectory(dir=a.out) as tmp:
        root = Path(tmp)
        authored = root / "authored.json"
        authored.write_text(json.dumps(source))
        incoming = root / "received.json"
        incoming.write_text(json.dumps(act.source))
        shared = root / "shared.json"
        subprocess.run(
            [sys.executable, CLI, "shared", item["gid"], design, shared], check=True
        )
        for key in ("shape_offset", "sparse_controls"):
            packet = root / (key + ".bin")
            result = root / key
            args = (
                ["pack", authored, design, packet]
                if key == "shape_offset"
                else ["pack_controls", authored, design, shared, body, packet]
            )
            subprocess.run([sys.executable, CLI, *args], check=True)
            subprocess.run(
                [sys.executable, CLI, "apply", incoming, packet, shared, body, result],
                check=True,
            )
            if packet.stat().st_size != int(expected[key]["bytes"]):
                raise ValueError("Changed packet")
            for stage, ref in (("repair", source), ("edit", target)):
                cut = read(result / (stage + ".json"))
                rp = metric(cut, ref)
                if abs(rp["sleeve_mm"] - float(expected[key][stage + "_mm"])) > 1e-7:
                    raise ValueError("Incorrect reconstructed endpoint")
                routes.append(
                    {
                        "rank": rank,
                        "method": key,
                        "stage": stage,
                        "source_mask": item["mask"],
                        "paper_pass": rp["full"],
                        "paper_mm": rp["sleeve_mm"],
                        "cut": store(a.out, sample.name, cut).parent.name,
                        "reference": store(a.out, sample.name, ref).parent.name,
                    }
                )
    atomic_table(a.out / "routes.csv", routes)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "rank": rank,
            "selection": "first bilateral garment of independent nine",
            "history": "synthetic normal redistribution in left front cap; identical published receipt",
            "cli": digest(CLI),
            "replay": digest(a.replay / "scores.csv"),
            "settings": digest(a.config),
            "code": digest(Path(__file__)),
            "reference": digest(a.reference / "protocol.json"),
            "cut_routes": digest(a.out / "routes.csv"),
        },
    )
    if not a.prepare_only:
        simulate_routes(a, sample, sim, routes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "cohort",
        "replay",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(k, type=lambda x: Path(x).resolve())
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
