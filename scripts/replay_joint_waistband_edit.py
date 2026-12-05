"""Test an independent, authorized waistband change during cross-edition sleeve repair."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from apply_joint_native_record import BAND, EDITIONS
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_ambiguous_native_handoff import SIDES, score
from test_external_sleeve_mounts import placed_boundary
from test_paired_release_grading import comparable
from test_personalized_ambiguous_edits import designs
from test_published_single_gather_edits import atomic_table
from test_unshared_native_lengths import author_length

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_record import pack_unilateral_edit


def author(a):
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    slot = cfg["waistband"]["width"]
    lo, hi = slot["range"]
    start = slot["v"]
    endpoint = hi if start < (lo + hi) / 2 else lo
    token = hashlib.sha256(("independent-waistband-v1:" + a.gid).encode()).digest()
    slot["v"] += (endpoint - start) * (
        0.2 + 0.15 * int.from_bytes(token[:6], "big") / 2**48
    )
    leaf = cfg["left"]["sleeve"]["length"]
    lo, hi = leaf["range"]
    length = author_length(a.gid, "lower", lo, hi)
    out = {
        "edition": scipy.__version__,
        "width": slot["v"],
        "length": length,
        "cuts": designs(a.gid, a.folder, cfg, length),
    }
    a.dest.write_text(json.dumps(out))


def part_errors(candidate, required):
    a, b = load_garmentcode(candidate), load_garmentcode(required)
    if not comparable(a, b):
        return None, None
    band, outside = [], []
    for name in a.panels:
        mm = float(
            np.linalg.norm(
                placed_boundary(a.panels[name]) - placed_boundary(b.panels[name]),
                axis=1,
            ).max()
        )
        if name in BAND:
            band.append(mm)
        elif "sleeve" not in name and "cuff" not in name:
            outside.append(mm)
    return max(band), max(outside)


def run(a):
    plan = a.cohort / "protocol.json"
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    public = folder / (folder.name + "_design_params.yaml")
    driver = Path(__file__).with_name("apply_joint_native_record.py").resolve()
    if digest(public) != item["design"] or scipy.__version__ != EDITIONS[0]:
        raise ValueError("Changed source or launching edition")
    a.out.mkdir(parents=True, exist_ok=True)
    modes = ("nominal", "copy", "measure")
    if a.style_only:
        modes = ("style",)
    elif a.component_only:
        modes = ("component",)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "driver": digest(driver),
            "modes": list(modes),
            "cohort": digest(plan),
            "rank": a.rank,
            "author": "private left length in lowest quartile; waistband width moved 20-35% of remaining distance to farther bound using an independent garment hash",
            "handoff": "two cross-edition directions, two damage states, two true sides; public inputs and identical packed byte for nominal, panel copy and seam measurement routes",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    cfg = load_yaml(public)["design"]
    rows = []
    with TemporaryDirectory(dir=a.out) as t:
        tmp = Path(t).resolve()
        refs = []
        for v in range(2):
            env = os.environ.copy()
            if v:
                env["PYTHONPATH"] = str(a.overlay) + os.pathsep + env["PYTHONPATH"]
            dest = tmp / "author.json"
            subprocess.run(
                [sys.executable, __file__, "author", gid, folder, dest],
                env=env,
                check=True,
            )
            refs.append(read(dest))
            dest.unlink()
            if refs[-1]["edition"] != EDITIONS[v]:
                raise ValueError("Wrong source program")
        template, body = tmp / "public.yaml", tmp / "body.yaml"
        template.symlink_to(public)
        body.symlink_to(folder / (folder.name + "_body_measurements.yaml"))
        received, wire, out = (
            tmp / s for s in ("receipt.json", "record.bin", "output.json")
        )
        for v, true in enumerate(refs):
            for state in ("plain", "both"):
                received.write_text(json.dumps(refs[1 - v]["cuts"][state]))
                for side in SIDES:
                    wire.write_bytes(
                        pack_unilateral_edit(
                            side,
                            v,
                            true["length"],
                            cfg["left"]["sleeve"]["length"]["range"],
                        )
                    )
                    for mode in modes:
                        subprocess.run(
                            [
                                sys.executable,
                                driver,
                                gid,
                                template,
                                body,
                                received,
                                wire,
                                out,
                                "--older-overlay",
                                a.overlay,
                                "--waistband",
                                mode,
                            ],
                            cwd=tmp,
                            check=True,
                        )
                        result = read(out)
                        if (result["side"], result["edition"]) != (side, v):
                            raise ValueError("Incorrect record dispatch")
                        for stage, key in (("repair", side), ("edit", "edit_" + side)):
                            doc, target = result[stage], true["cuts"][key]
                            paper, flat, placed = score(doc, target)
                            band, outside = part_errors(doc, target)
                            rows.append(
                                {
                                    "rank": a.rank,
                                    "source_edition": v,
                                    "receipt": state,
                                    "side": side,
                                    "mode": mode,
                                    "stage": stage,
                                    "true_width": true["width"],
                                    "read_width": result["width"],
                                    "sleeve_flat_mm": flat,
                                    "placed_mm": placed,
                                    "band_mm": band,
                                    "other_placed_mm": outside,
                                    "pass": int(
                                        paper and placed is not None and placed <= 3
                                    ),
                                }
                            )
                        out.unlink()
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("author")
    s.add_argument("gid")
    s.add_argument("folder", type=Path)
    s.add_argument("dest", type=Path)
    s = sub.add_parser("trial")
    for k in ("data", "cohort", "overlay", "out"):
        s.add_argument(k, type=Path)
    s.add_argument("--rank", type=int, required=True)
    controls = s.add_mutually_exclusive_group()
    controls.add_argument("--style-only", action="store_true")
    controls.add_argument("--component-only", action="store_true")
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        author(a)
