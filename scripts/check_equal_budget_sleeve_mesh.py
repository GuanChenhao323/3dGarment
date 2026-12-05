"""Compare two three-byte sleeve handoffs through native CAD and unaffected material triangles."""

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_frozen_native_side_intents import SIDES
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_measurement import (
    pack_measured_pair,
    pack_precise_pair,
    read_measured_pair,
    read_precise_pair,
)


def mesh(doc, scale, out):
    with TemporaryDirectory(dir=out) as tmp:
        spec = Path(tmp) / "input.json"
        res = Path(tmp) / "mesh.json"
        spec.write_text(json.dumps(doc))
        subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__)
                    .resolve()
                    .with_name("test_intact_sleeve_triangulation.py")
                ),
                "worker",
                str(spec),
                str(scale),
                str(res),
            ],
            env={**os.environ, "PYTHONHASHSEED": "0"},
            check=True,
        )
        return read(res)


def assess(a, rank, item, old):
    folder = a.data.joinpath(*item["gid"].split("__"))
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    src = prepare_actions(a.data, item)
    bounds = src.bounds
    original_measure, _ = observed(src.source, fine=True)
    coarse = pack_measured_pair(src.declared, original_measure, bounds)
    fine = pack_precise_pair(src.declared, bounds)
    q, _ = read_measured_pair(coarse, original_measure, bounds)
    original = [side_bytes(src.source, s) for s in SIDES]
    ref = mesh(src.source, scale, a.out)
    if mesh(src.source, scale, a.out) != ref:
        raise ValueError("Unstable native source mesh")
    receipts = {"intact": src.declared}
    for i, s in enumerate(SIDES):
        lo, hi = bounds[i]
        near = max(
            lo,
            min(
                hi,
                q[i] + (0.45 if src.declared[i] <= q[i] else -0.45) * ((hi - lo) / 127),
            ),
        )
        for name, v in (("erased", 1.0), ("positive", 1.5), ("within_bin", near)):
            current = list(src.declared)
            current[i] = v
            receipts[s + "_" + name] = tuple(current)
    rows = []
    panels = []
    for arm, received in receipts.items():
        act = prepare_actions(a.data, item, received)
        measurements, states = observed(act.incoming, fine=True)
        cq, accept_coarse = read_measured_pair(coarse, measurements, bounds)
        fq, accept_fine = read_precise_pair(fine, measurements, states, bounds)
        same = [
            side_bytes(act.incoming, s) == r
            for s, r in zip(SIDES, original, strict=True)
        ]
        for method, amount, keep in (
            ("measured_residual", cq, accept_coarse),
            ("precision_11", fq, (False, False)),
            ("precision_11_gate", fq, accept_fine),
        ):
            fixed = deepcopy(act.candidate(amount))
            if all(keep):
                fixed = act.incoming
            elif fixed is not None:
                for i, s in enumerate(SIDES):
                    if keep[i]:
                        for half in ("f", "b"):
                            k = f"{s}_sleeve_{half}"
                            fixed["pattern"]["panels"][k] = deepcopy(
                                act.incoming["pattern"]["panels"][k]
                            )
            edited = (
                relative(fixed, act.draft(amount), act.draft(act.future(amount)))
                if fixed is not None
                else None
            )
            rp, ep = metric(fixed, act.source), metric(edited, act.target)
            saved = sum(
                v and fixed is not None and side_bytes(fixed, s) == r
                for v, s, r in zip(same, SIDES, original, strict=True)
            )
            joint = int(rp["full"] and ep["full"])
            if method != "precision_11_gate":
                expected = old[rank, arm, method]
                if (
                    abs(float(expected["repair_mm"]) - rp["sleeve_mm"]) > 1e-7
                    or abs(float(expected["edit_mm"]) - ep["sleeve_mm"]) > 1e-7
                    or int(expected["joint"]) != joint
                    or int(expected["intact_preserved"]) != saved
                ):
                    raise ValueError(
                        "Runtime packet does not reproduce frozen native endpoint"
                    )
            rows.append(
                {
                    "rank": rank,
                    "arm": arm,
                    "method": method,
                    "bytes": 3,
                    "intact_sides": sum(same),
                    "intact_preserved": saved,
                    "changed_copied": sum(
                        k and not v for k, v in zip(keep, same, strict=True)
                    ),
                    "joint": joint,
                    "repair_mm": rp["sleeve_mm"],
                    "edit_mm": ep["sleeve_mm"],
                    "edit_cap_mm": ep["cap_mm"],
                }
            )
            if arm.endswith("_erased"):
                current = mesh(fixed, scale, a.out)
                for k, v in current.items():
                    panels.append(
                        {
                            "rank": rank,
                            "arm": arm,
                            "method": method,
                            "panel": k,
                            "intact_side": int(same[SIDES.index(k.split("_")[0])]),
                            "vertices": v[0],
                            "faces": v[1],
                            "source_faces": ref[k][1],
                            "same_material_mesh": int(v == ref[k]),
                        }
                    )
    return rows, panels


def run(a):
    plan = a.cohort / "protocol.json"
    c = read(plan)
    if c["positions"] != [1729, 1878] or read(a.previous / "protocol.json")[
        "cohort"
    ] != digest(plan):
        raise ValueError("Unmatched outcomes")
    old = {
        (int(r["rank"]), r["arm"], r["method"]): r
        for r in table(a.previous / "scores.csv")
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(plan),
            "reference": digest(a.previous / "scores.csv"),
            "script": digest(Path(__file__)),
            "codec": digest(
                Path(__file__).resolve().parents[1]
                / "sewable/core/sleeve_measurement.py"
            ),
        },
    )
    rows = []
    panels = []
    for n, item in enumerate(c["roster"], 1):
        dest = a.out / f"r{n:03}.csv"
        pm = a.out / f"m{n:03}.csv"
        if not dest.exists() or not pm.exists():
            r, p = assess(a, n, item, old)
            atomic_table(pm, p)
            atomic_table(dest, r)
        rows.extend(table(dest))
        panels.extend(table(pm))
    atomic_table(a.out / "scores.csv", rows)
    atomic_table(a.out / "panels.csv", panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
