"""Use the frozen model's raw or unilateral-constrained sleeve decision in the same native editor."""

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, ratio, render, score, transition
from test_published_single_gather_edits import atomic_table


def library(gid, folder):
    docs = render(gid, folder)
    cfg = deepcopy(load_yaml(folder / (folder.name + "_design_params.yaml"))["design"])
    for branch in (cfg["left"], cfg):
        slot = branch["sleeve"]["connect_ruffle"]
        hi = slot["range"][1]
        slot["v"] = min(hi, min(1.5, 1 + 0.75 * (hi - 1)) + 0.05)
    docs["edit_both"] = draft_design(gid, folder, cfg)
    return docs


def run(a):
    plan = a.cohort / "protocol.json"
    frozen = read(a.pred / "protocol.json")
    if frozen["cohort"] != digest(plan):
        raise ValueError("Different model cohort")
    item = read(plan)["roster"][frozen["rank"] - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "frozen": digest(a.pred / "protocol.json"),
            "sides": digest(a.pred / "sides.csv"),
            "code": digest(Path(__file__)),
            "raw": "honor both per-side decisions, unknown means abstention; one-known-gather variant forces the larger predicted positive allowance, tie left; same public amplitude levels and mounted editor",
        },
    )
    first = library(gid, folder)
    with TemporaryDirectory(dir=a.out) as tmp:
        p = Path(tmp) / "old.json"
        subprocess.run(
            [sys.executable, __file__, "render", gid, folder, p],
            env={
                **os.environ,
                "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
            },
            check=True,
        )
        other = read(p)
    decisions = {(r["edition"], r["receipt"]): r for r in table(a.pred / "sides.csv")}
    rows = []
    for src, donor in ((first, other), (other, first)):
        for state in ("plain", "both"):
            receipt = src[state]
            rec = decisions[src["scipy"], state]
            incoming = min(
                ("plain", "both"),
                key=lambda k: np.linalg.norm(ratio(receipt) - ratio(donor[k])),
            )
            for method, selected in (
                (
                    "raw",
                    {"00": "plain", "10": "left", "01": "right", "11": "both"}.get(
                        rec["flags"]
                    ),
                ),
                ("unilateral", rec["forced_side"]),
            ):
                cut = edited = None
                if selected is not None:
                    future = "edit_" + selected if selected != "plain" else "plain"
                    try:
                        cut = transition(
                            receipt, donor[incoming], donor[selected], "both", "mounted"
                        )
                        edited = transition(
                            cut,
                            donor[selected],
                            donor[future],
                            selected if selected in SIDES else "both",
                            "mounted",
                        )
                    except (ValueError, KeyError):
                        pass
                for hidden in SIDES:
                    rp, _, r = score(cut, src[hidden])
                    ep, _, e = score(edited, src["edit_" + hidden])
                    rows.append(
                        {
                            "rank": frozen["rank"],
                            "edition": src["scipy"],
                            "receipt": state,
                            "hidden": hidden,
                            "method": method,
                            "selected": selected or "unknown",
                            "side_correct": int(selected == hidden),
                            "repair_flat": rp,
                            "edit_flat": ep,
                            "repair_placed_mm": r,
                            "edit_placed_mm": e,
                            "joint": int(
                                bool(
                                    rp
                                    and ep
                                    and r is not None
                                    and e is not None
                                    and max(r, e) <= 3
                                )
                            ),
                        }
                    )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    t = subs.add_parser("trial")
    for k in ("data", "cohort", "overlay", "pred", "out"):
        t.add_argument(k, type=Path)
    e = subs.add_parser("render")
    e.add_argument("gid")
    e.add_argument("folder", type=Path)
    e.add_argument("dest", type=Path)
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        a.dest.write_text(json.dumps(library(a.gid, a.folder)))
