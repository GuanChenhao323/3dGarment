"""Does keeping the untouched CAD sleeve preserve its native material triangulation?"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_frozen_native_side_intents import SIDES
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import mesh_at
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes, tag
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import unpack_sleeves


def worker(a):
    random.seed(0)
    np.random.seed(0)
    mesh = mesh_at(read(a.spec), a.spec.parent, "control", a.resolution)
    result = {}
    for side in SIDES:
        for half in ("f", "b"):
            k = f"{side}_sleeve_{half}"
            panel = mesh.panels[k]
            xyz = np.rint(np.asarray(panel.panel_vertices) * 1e9).astype("<i8")
            points, ids = np.unique(xyz, axis=0, return_inverse=True)
            faces = np.sort(ids.ravel()[np.asarray(panel.panel_faces)], axis=1)
            triangles = faces[np.lexsort(faces.T[::-1])].astype("<i8")
            result[k] = [
                len(xyz),
                len(triangles),
                hashlib.sha256(points.tobytes() + triangles.tobytes()).hexdigest(),
            ]
    a.out.write_text(json.dumps(result))


def run(a):
    plan = read(a.cohort / "protocol.json")
    if plan["positions"] != [1345, 1728]:
        raise ValueError("Wrong roster")
    n, item = next((i, v) for i, v in enumerate(plan["roster"], 1) if v["mask"] == "11")
    folder = a.data.joinpath(*item["gid"].split("__"))
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "plan": digest(a.cohort / "protocol.json"),
            "rank": n,
            "selection": "first bilateral garment",
            "scale": scale,
            "code": digest(Path(__file__)),
            "grid_mm": 1e-8,
        },
    )
    source = prepare_actions(a.data, item)
    bounds, _, blob = author_record(a.data, item)
    pair = unpack_sleeves(blob, bounds)
    cuts = {"source": source.source, "repeat_source": source.source}
    for i, side in enumerate(SIDES):
        incoming = list(source.declared)
        incoming[i] = 1.0
        act = prepare_actions(a.data, item, tuple(incoming))
        base = act.candidate(pair)
        fixed = deepcopy(base)
        for s in SIDES:
            if tag(side_bytes(act.source, s)) == tag(side_bytes(act.incoming, s)):
                for half in ("f", "b"):
                    k = f"{s}_sleeve_{half}"
                    fixed["pattern"]["panels"][k] = deepcopy(
                        act.incoming["pattern"]["panels"][k]
                    )
        cuts[side + "_regenerate"] = base
        cuts[side + "_tag"] = fixed
    rows = []
    for name, doc in cuts.items():
        with TemporaryDirectory(dir=a.out) as temp:
            spec = Path(temp) / "input.json"
            result = Path(temp) / "result.json"
            spec.write_text(json.dumps(doc))
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "worker",
                    str(spec),
                    str(scale),
                    str(result),
                ],
                env={**os.environ, "PYTHONHASHSEED": "0"},
                check=True,
            )
            current = read(result)
        if name == "source":
            ref = current
        if name == "repeat_source" and ref != current:
            raise ValueError("Identical source did not reproduce in a fresh process")
        for side in SIDES:
            for half in ("f", "b"):
                k = f"{side}_sleeve_{half}"
                rows.append(
                    {
                        "rank": n,
                        "cut": name,
                        "panel": k,
                        "vertices": current[k][0],
                        "faces": current[k][1],
                        "source_faces": ref[k][1],
                        "same_panel_cad": int(
                            doc["pattern"]["panels"][k]
                            == source.source["pattern"]["panels"][k]
                        ),
                        "same_material_mesh": int(current[k] == ref[k]),
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(required=True)
    a = subs.add_parser("run")
    for k in ("data", "cohort", "out"):
        a.add_argument(k, type=Path)
    a.set_defaults(func=run)
    a = subs.add_parser("worker")
    a.add_argument("spec", type=Path)
    a.add_argument("resolution", type=float)
    a.add_argument("out", type=Path)
    a.set_defaults(func=worker)
    args = p.parse_args()
    args.func(args)
