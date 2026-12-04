"""Rank executable repairs by the smallest maximum area-implied principal stretch on four panels."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import igl
import numpy as np
from audit_frozen_native_side_intents import samples
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from pygarment.meshgen.boxmeshgen import BoxMesh
from scipy.spatial import cKDTree
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table, one
from test_released_sleeve_area import area
from test_transverse_sleeve_tape import panel_registration, registered_patch

NAMES = tuple(f"{s}_sleeve_{h}" for s in ("left", "right") for h in ("f", "b"))


def mesh_at(doc, tmp, sid, scale):
    doc = deepcopy(doc)
    p = doc["pattern"]
    p["panel_order"] = [x for x in p["panel_order"] if x is not None]
    sp = tmp / (sid + "_specification.json")
    sp.write_text(json.dumps(doc))
    mesh = BoxMesh(str(sp), scale)
    mesh.load()
    return mesh


def flat_areas(mesh):
    return np.array(
        [
            area(
                10 * np.asarray(mesh.panels[n].panel_vertices),
                np.asarray(mesh.panels[n].panel_faces),
            )
            for n in NAMES
        ]
    )


def observe(mesh, folder, hashes, panel_measure=None):
    sid = folder.name
    rest, pose = (folder / (sid + suffix) for suffix in ("_boxmesh.ply", "_sim.ply"))
    if digest(rest) != hashes["box"] or digest(pose) != hashes["pose"]:
        raise ValueError("Different source surface")
    y, fy = igl.read_triangle_mesh(str(rest))
    z, fz = igl.read_triangle_mesh(str(pose))
    if not np.array_equal(fy, fz) or y.shape != z.shape:
        raise ValueError("Different material topology")
    surface = (cKDTree(10 * y), 10 * z, {tuple(sorted(face)) for face in fy})
    measures = []
    draped = []
    for name in NAMES:
        faces, hits, _, final, archive = panel_registration(mesh, surface, name)
        patch, reason = registered_patch(faces, hits, final, archive)
        if patch is None:
            raise ValueError("Previously matched sleeve patch failed: " + reason)
        draped.append(area(patch, faces))
        if panel_measure is not None:
            measures.append(panel_measure(name, patch, faces))
    result = {"drape": np.array(draped), "flat": flat_areas(mesh)}
    if panel_measure is not None:
        result["panel_measure"] = np.array(measures)
    return result


def case(a, tmp, n, gid, example, decisions, cases, hashes):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    spec = folder / (sid + "_specification.json")
    cfg = folder.parent / ("dataset_properties_" + folder.parent.name + ".yaml")
    if digest(spec) != hashes["source"] or digest(cfg) != hashes["settings"]:
        raise ValueError("Different release or scale")
    scale = simulation_settings(cfg)["resolution_scale"]
    measured = observe(mesh_at(read(spec), tmp, sid, scale), folder, hashes)
    values = {}
    cache = {}

    def collect(side, mask, source, target, fixed, edited):
        key = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).digest()
        if key not in cache:
            mesh = mesh_at(fixed, tmp, sid, scale)
            cache[key] = flat_areas(mesh)
        values[side, mask] = cache[key]

    for side in ("left", "right"):
        receipt = a.edits / f"r{n:03}_{side}.json"
        (tmp / receipt.name).write_bytes(receipt.read_bytes())
    _, bank, _, replayed = one(
        SimpleNamespace(dataset=a.dataset, out=tmp),
        n,
        gid,
        example,
        decisions,
        collect_cuts=collect,
    )
    if any(cases[k] != v for k, v in replayed.items()):
        raise ValueError("Different input design")
    scores = []
    grades = []
    for side in ("left", "right"):
        for obs, surface in measured.items():
            costs = {}
            for mask in ("00", "01", "10", "11"):
                flat = values[side, mask]
                ratios = np.sqrt(np.maximum(surface / flat, flat / surface))
                costs[mask] = float(max(ratios))
                scores.append(
                    dict(
                        rank=n,
                        damage=side,
                        observation=obs,
                        mask=mask,
                        lower_k=costs[mask],
                        **{k: float(v) for k, v in zip(NAMES, ratios, strict=True)},
                    )
                )
            for prior, masks in (
                ("free", ("00", "01", "10", "11")),
                ("one", ("01", "10")),
            ):
                ranked = sorted(masks, key=costs.get)
                first, second = ranked[:2]
                gap = costs[second] - costs[first]
                chosen = first if gap > 1e-12 else ""
                truth = cases[f"r{n:03}_{side}"]["source"]
                matched = [
                    r for r in bank if r["damage"] == side and r["mask"] == chosen
                ]
                grades.append(
                    {
                        "rank": n,
                        "damaged_side": side,
                        "source": truth,
                        "method": "material_" + obs + "_" + prior,
                        "selected": chosen,
                        "correct": int(chosen == truth),
                        "joint": matched[0]["joint"] if matched else 0,
                        "best_k": costs[first],
                        "margin_k": gap,
                        "correct_k": costs[truth],
                    }
                )
    return bank, scores, grades


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    files = {
        k: digest(f)
        for k, f in (
            ("edits", a.edits / "protocol.json"),
            ("surfaces", a.surfaces / "protocol.json"),
            ("audit", a.audit / "protocol.json"),
            ("actions", a.edits / "damage_action_bank.csv"),
            ("script", Path(__file__)),
        )
    }
    study = read(a.edits / "protocol.json")
    reg = read(a.surfaces / "protocol.json")
    if reg["edits"] != files["edits"] or study["audit"] != files["audit"]:
        raise ValueError("Incompatible enrollment")
    protocol, records = samples(a.clean)
    by_rank = {
        int(r["rank"]): r
        for r in table(a.audit / "scores.csv")
        if r["method"] == "operator_only"
        and r["arm"] == "clean"
        and r["different_class"] == "1"
    }
    inputs = {
        (int(r["rank"]), r["damage"], r["mask"]): r
        for r in table(a.edits / "damage_action_bank.csv")
    }
    if protocol["adapter_sha256"] != study["adapter_sha256"] or set(by_rank) != set(
        reg["ranks"]
    ):
        raise ValueError("Different source roster")
    ranks = sorted(by_rank)[:1] if a.first else sorted(by_rank)
    final_scores = []
    final_grades = []
    record_json(a.out / "protocol.json", dict(**files, ranks=ranks))
    for n in ranks:
        dest = a.out / f"rank_{n:03}"
        if not dest.is_dir():
            gid = list(records)[n - 1]
            with TemporaryDirectory(dir=a.out) as td:
                tmp = Path(td)
                bank, scores, grades = case(
                    a,
                    tmp,
                    n,
                    gid,
                    records[gid][0],
                    [by_rank[n]],
                    study["cases"],
                    reg["materials"][str(n)],
                )
                for r in bank:
                    prior = inputs[n, r["damage"], r["mask"]]
                    if (
                        int(prior["joint"]) != r["joint"]
                        or abs(float(prior["repair_sleeve_mm"]) - r["repair_sleeve_mm"])
                        > 1e-6
                    ):
                        raise ValueError("Candidate repair changed")
                saved = tmp / "scores"
                saved.mkdir()
                atomic_table(saved / "candidates.csv", scores)
                atomic_table(saved / "grades.csv", grades)
                saved.rename(dest)
        final_scores.extend(table(dest / "candidates.csv"))
        final_grades.extend(table(dest / "grades.csv"))
    atomic_table(a.out / "candidates.csv", final_scores)
    atomic_table(a.out / "grades.csv", final_grades)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("clean", "dataset", "audit", "edits", "surfaces", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
