"""Replay both natural ambiguity cases with a source byte and independent CLI processes."""

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical, observed_doc
from register_paired_sleeve_bodies import load_yaml
from screen_published_gather_reductions import REQUESTS, decisions, move
from summarize_mixed_export_edits import read as table
from test_gather_edit_sequence import states
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric

from sewable.core.sleeve_menu import pack_menu_unilateral, unpack_menu_unilateral


def run(a):
    (event,) = [r for r in table(a.prior / "screen.csv") if r["selection"] == "event"]
    plan = a.cohort / "protocol.json"
    if read(a.prior / "protocol.json")["roster"] != digest(plan):
        raise ValueError("Natural replay belongs to another cohort")
    rank = int(event["rank"])
    item = read(plan)["roster"][rank - 1]
    actions = prepare_actions(a.data, item, (1.0, 1.0))
    side = item["mask"].index("1")
    source = actions.declared[side]
    folder = a.data.joinpath(*item["gid"].split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Different source design")
    cli = Path(__file__).with_name("apply_gather_reduction.py").resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": item["design"],
            "body": digest(body),
            "screen": digest(a.prior / "screen.csv"),
            "code": digest(Path(__file__)),
            "cli": digest(cli),
            "rank": rank,
            "case": "registered reduction and exact-tie negative response",
        },
    )
    rows = []
    with TemporaryDirectory(dir=a.out) as tmp:
        receive = Path(tmp)
        template = load_yaml(design)
        for sec in (template["design"]["left"], template["design"]):
            sec["sleeve"]["connect_ruffle"]["v"] = 1.0
        (receive / "current.yaml").write_text(yaml.safe_dump(template, sort_keys=False))
        blank = deepcopy(template)
        for sec in (blank["design"]["left"], blank["design"]):
            del sec["sleeve"]["connect_ruffle"]["v"]
        (receive / "template.yaml").write_text(yaml.safe_dump(blank, sort_keys=False))
        (receive / "incoming.json").write_text(
            json.dumps(actions.incoming, allow_nan=False)
        )
        (receive / "body.yaml").symlink_to(body.resolve())

        def invoke(args, status=0):
            r = subprocess.run(
                [sys.executable, str(cli), *map(str, args)],
                cwd=receive,
                capture_output=True,
                text=True,
            )
            if r.returncode != status:
                raise ValueError(
                    f"Unexpected exit code {r.returncode}: {r.stderr[-600:]}"
                )
            return r.stdout

        def same(a, b):
            return canonical(observed_doc(a, True)) == canonical(observed_doc(b, True))

        for mode in ("center", "menu"):
            record = mode + ".bin"
            options = [] if mode == "center" else ["--menu", *map(str, REQUESTS)]
            invoke(["encode", design, record, *options])
            packet = (receive / record).read_bytes()
            if len(packet) != 1:
                raise ValueError("Source record exceeds one byte")
            fixed = mode + "_repaired.json"
            invoke(
                [
                    "repair",
                    "current.yaml",
                    record,
                    "incoming.json",
                    "body.yaml",
                    item["gid"],
                    fixed,
                    *options,
                ]
            )
            actual_fixed = read(receive / fixed)
            for case, d in (
                ("cohort", float(event["decrement"])),
                ("tie", source - 1.0),
            ):
                traces, flags = decisions(
                    item["mask"], actions.declared, actions.bounds, d
                )
                if mode == "center":
                    seq = traces["queried"]
                    expect = flags["center_byte"]
                    asked = flags["query"]
                else:
                    wire = pack_menu_unilateral(
                        item["mask"], actions.declared, actions.bounds, REQUESTS
                    )
                    q = unpack_menu_unilateral(wire, actions.bounds, REQUESTS)[side]
                    seq = tuple(
                        (v, 1.0) if side == 0 else (1.0, v)
                        for v in states(q, 1.0 + d, actions.bounds[side][1])
                    )
                    expect = wire[0]
                    asked = 0
                if packet[0] != expect or not same(
                    actual_fixed, actions.candidate(seq[0])
                ):
                    raise ValueError(
                        "Independent sender byte or receiver repair differs"
                    )
                out = mode + "_" + case
                cmd = [
                    "edit",
                    "template.yaml",
                    record,
                    fixed,
                    "body.yaml",
                    item["gid"],
                    out,
                    "--decrement",
                    d,
                    *options,
                ]
                if asked:
                    response = json.loads(invoke(cmd, 3))
                    if (
                        response["status"] != "reply_required"
                        or response["cutoff"] != 1.0 + d
                        or (receive / out).exists()
                    ):
                        raise ValueError("Missing or premature query result")
                    cmd += ["--survives", "yes" if source > 1.0 + d else "no"]
                invoke(cmd)
                row = {
                    "case": case,
                    "mode": mode,
                    "wire": packet[0],
                    "query": asked,
                    "true_survival": int(source > 1 + d),
                    "pred_survival": int(seq[1][side] > 1),
                }
                expected = actions.candidate(seq[0])
                for j, (stage, file) in enumerate(
                    (
                        ("repair", fixed),
                        ("reduce", out + "/reduced.json"),
                        ("increase", out + "/increased.json"),
                    )
                ):
                    if j:
                        expected = move(actions, expected, seq[j - 1], seq[j])
                    doc = read(receive / file)
                    if not same(expected, doc):
                        raise ValueError(f"Standalone file differs at {stage}")
                    target = move(
                        actions, actions.source, actions.declared, traces["exact"][j]
                    )
                    g = metric(doc, target)
                    row[stage + "_pass"], row[stage + "_mm"] = (
                        int(g["full"]),
                        g["sleeve_mm"],
                    )
                rows.append(row)
    atomic_table(a.out / "files.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "prior", "out"):
        p.add_argument(k, type=lambda s: Path(s).resolve())
    run(p.parse_args())
