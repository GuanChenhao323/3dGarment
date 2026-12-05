"""Grade selective edits before draping, in millimetres in the native avatar frame."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from apply_native_sleeve_edit import apply_edit
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_paired_release_grading import same_panel
from test_published_single_gather_edits import atomic_table
from test_versioned_native_programs import render
from transfer_sleeve_mounts import mounted_panels, move_mounts

from sewable.core.pattern import _euler_xyz_matrix, load_garmentcode


def placed_boundary(panel):
    t = np.linspace(0, 1, 129)
    points = []
    for edge in panel.edges:
        if edge.kind == "line":
            pts = edge.start + t[:, None] * (edge.end - edge.start)
        elif edge.kind == "arc":
            c, r, start, sweep = edge._angles()
            angles = start + sweep * t
            pts = c + r * np.column_stack((np.cos(angles), np.sin(angles)))
        else:
            pts = edge.basis(t).T @ np.asarray(edge.pts)
        points.append(pts)
    xy = np.vstack(points)
    R = _euler_xyz_matrix(panel.placement["rotation"])
    return xy @ R[:, :2].T + np.asarray(panel.placement["translation"])


def grade(cut, target, members, side):
    patterns = [load_garmentcode(v) for v in (cut, target)]
    moving_sleeve = {f"{side}_sleeve_{h}" for h in ("f", "b")}
    mounts = members - moving_sleeve
    errors = {
        "placed_mm": 0.0,
        "sleeve_mm": 0.0,
        "attachment_mm": 0.0,
        "outside_mm": 0.0,
        "translation_mm": 0.0,
    }
    if patterns[0].panels.keys() != patterns[1].panels.keys():
        raise ValueError("Panel set changed")
    for name, p in patterns[0].panels.items():
        q = patterns[1].panels[name]
        if not same_panel(p, q):
            raise ValueError("Source edit topology differs")
        dp = float(
            np.linalg.norm(
                np.subtract(p.placement["translation"], q.placement["translation"])
            )
        )
        e = float(np.linalg.norm(placed_boundary(p) - placed_boundary(q), axis=1).max())
        field = (
            "sleeve_mm"
            if name in moving_sleeve
            else "attachment_mm"
            if name in mounts
            else "outside_mm"
        )
        errors[field] = max(errors[field], e)
        errors["placed_mm"] = max(errors["placed_mm"], e)
        errors["translation_mm"] = max(errors["translation_mm"], dp)
    return errors


def assess(a, item, rank, tmp):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed source")
    current = render(gid, folder, single_side=True)
    dest = tmp / "older.json"
    subprocess.run(
        [
            sys.executable,
            Path(__file__).with_name("test_external_single_side_edits.py"),
            "render",
            gid,
            folder,
            dest,
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
        },
        check=True,
    )
    older = read(dest)
    if (current["scipy"], older["scipy"]) != ("1.15.3", "1.14.1") or current[
        "header"
    ] != older["header"]:
        raise ValueError("Different source editions or amplitude signal")
    rows = []
    for donor, src in ((current, older), (older, current)):
        orig = src["exact_repair"]
        before = donor["quantized_repair"]
        for side in ("left", "right"):
            goal = src["exact_" + side]
            after = donor["quantized_" + side]
            members = mounted_panels(orig, side)
            base = apply_edit(orig, before, after, side)
            try:
                moved = move_mounts(base, before, after, side)
                status = "ok"
            except ValueError as ex:
                moved = None
                status = str(ex)
            for method, cut in (
                ("fixed_placements", base),
                ("transfer_placements", moved),
            ):
                score = (
                    grade(cut, goal, members, side)
                    if cut is not None
                    else dict.fromkeys(
                        (
                            "placed_mm",
                            "sleeve_mm",
                            "attachment_mm",
                            "outside_mm",
                            "translation_mm",
                        )
                    )
                )
                outside_ok = int(
                    cut is not None
                    and all(
                        cut["pattern"]["panels"][n] == v
                        for n, v in orig["pattern"]["panels"].items()
                        if n not in members
                    )
                )
                shape_ok = int(
                    cut is not None
                    and all(
                        {
                            k: v
                            for k, v in cut["pattern"]["panels"][n].items()
                            if k != "translation"
                        }
                        == {k: v for k, v in panel.items() if k != "translation"}
                        for n, panel in base["pattern"]["panels"].items()
                    )
                )
                rows.append(
                    {
                        "rank": rank,
                        "donor": donor["scipy"],
                        "side": side,
                        "method": method,
                        "attachments": len(members) - 2,
                        "status": status if cut is None else "ok",
                        "outside_exact": outside_ok,
                        "same_flat_and_rotation": shape_ok,
                        "placed_pass": int(cut is not None and score["placed_mm"] <= 3),
                        **score,
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "operator": digest(Path(__file__).with_name("transfer_sleeve_mounts.py")),
            "metric": "maximum matched native boundary displacement at 129 parameters per edge after initial avatar-frame placement; independently executed exact one-sided source target; no cloth integration",
            "scope": "requested sleeve and source/donor-agreed stitch-connected components before crossing a torso, other panels exact; two seven-bit donor amplitudes",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        path = a.out / f"r{rank:03d}.csv"
        if not path.exists():
            with TemporaryDirectory(dir=a.out) as t:
                atomic_table(path, assess(a, item, rank, Path(t)))
        rows.extend(table(path))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "overlay", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
