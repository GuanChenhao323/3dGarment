"""Replay the published action bank and independently simulate the first valid source for each side."""

import argparse
import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import igl
import numpy as np
import yaml
from audit_frozen_native_side_intents import samples
from audit_published_hem_body_contacts import inspect, native_avatar
from diagnose_native_gather_drape import simulation_settings
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table, one


def prepared(a):
    av = read(a.avatar / "protocol.json")
    if av["edits"] != digest(a.edits / "protocol.json") or av["body"] != digest(a.body):
        raise ValueError("Changed source or collider")
    rows = table(a.avatar / "scores.csv")
    rank = min(
        int(r["rank"])
        for r in rows
        if r["valid"] == "1" and r["source"] == a.source_side
    )
    _, samples_by_gid = samples(a.clean)
    gid = list(samples_by_gid)[rank - 1]
    original = samples_by_gid[gid][0]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    if digest(a.body) != digest(
        a.system
        / read(a.system / "system.json")["bodies_default_path"]
        / "mean_all.obj"
    ):
        raise ValueError("Different solver collider")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(a.control / "release_config.yaml")
    cfg["sim"]["config"] = simulation_settings(
        folder.parent / "dataset_properties_default_body.yaml"
    )
    a.config = a.out / "release_config.yaml"
    if not a.config.exists():
        with a.config.open("x") as f:
            yaml.safe_dump(cfg, f)
    if load_yaml(a.config) != cfg:
        raise ValueError("Different solver settings")
    a.resolution = cfg["sim"]["config"]["resolution_scale"]
    a.sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    if digest(a.sim) != read(a.control / "protocol.json")["simulator"]:
        raise ValueError("Simulator implementation changed")
    previous = read(a.edits / "protocol.json")
    if previous["audit"] != digest(a.audit / "protocol.json"):
        raise ValueError("Altered audit")
    raw = table(a.edits / "local_results.csv") + table(a.panels / "scores.csv")
    selected = {
        (r["damaged_side"], r["method"]): r for r in raw if int(r["rank"]) == rank
    }
    methods = ("receipt_model", "source_model", "panel_draped_normalized_area")
    decisions = [
        r
        for r in table(a.audit / "scores.csv")
        if int(r["rank"]) == rank
        and r["method"] == "operator_only"
        and r["arm"] == "clean"
    ]
    if len(decisions) != 1:
        raise ValueError("Missing registered clean decision")
    paths = {}

    def store(doc):
        if doc is None:
            raise ValueError("Missing registered cut")
        d = deepcopy(doc)
        pat = d["pattern"]
        order = [n for n in pat["panel_order"] if n is not None]
        if len(order) != len(set(order)) or set(order) != set(pat["panels"]):
            raise ValueError("Invalid release panel order")
        pat["panel_order"] = order
        d.setdefault("parameters", {})
        d.setdefault("parameter_order", [])
        key = hashlib.sha256(
            json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        dest = a.out / "cuts" / key / (sid + "_specification.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        record_json(dest, d)
        return dest

    def capture(side, mask, source, target, fixed, edited):
        if "source" not in paths:
            paths["source"] = {
                s: store(doc) for s, doc in (("repair", source), ("edit", target))
            }
        for m in methods:
            if selected[side, m]["selected"] == mask:
                paths[side + "_" + m] = {
                    s: store(doc) for s, doc in (("repair", fixed), ("edit", edited))
                }

    with TemporaryDirectory(dir=a.out) as td:
        opts = SimpleNamespace(dataset=a.dataset, out=Path(td))
        for side in ("left", "right"):
            receipt = a.edits / f"r{rank:03}_{side}.json"
            shutil.copyfile(receipt, Path(td) / receipt.name)
        _, replay, _, cases = one(
            opts, rank, gid, original, decisions, collect_cuts=capture
        )
        for key, c in cases.items():
            if c != previous["cases"][key]:
                raise ValueError("Replayed localized receipt changed")
            if digest(Path(td) / (key + ".json")) != digest(a.edits / (key + ".json")):
                raise ValueError("Different incoming cut")
    bank = {
        (r["damage"], r["mask"]): r
        for r in table(a.edits / "damage_action_bank.csv")
        if int(r["rank"]) == rank
    }
    for r in replay:
        old = bank[r["damage"], r["mask"]]
        if any(int(old[k]) != r[k] for k in ("repair", "edit", "joint")) or any(
            abs(float(old[k]) - r[k]) > 1e-6
            for k in ("repair_sleeve_mm", "edit_sleeve_mm")
        ):
            raise ValueError("Archived cut metrics changed")
    routing = []
    for s in ("repair", "edit"):
        for side in ("left", "right"):
            for method in methods:
                pred = selected[side, method]
                row = bank[side, pred["selected"]]
                routing.append(
                    {
                        "rank": rank,
                        "source": a.source_side,
                        "changed": side,
                        "method": method,
                        "step": s,
                        "mask": pred["selected"],
                        "paper_pass": int(row[s]),
                        "paper_sleeve_mm": row[s + "_sleeve_mm"],
                        "cut": paths[side + "_" + method][s].parent.name,
                        "reference": paths["source"][s].parent.name,
                    }
                )
    atomic_table(a.out / "routes.csv", routing)
    record_json(
        a.out / "protocol.json",
        {
            "rank": rank,
            "source": a.source_side,
            "avatar": digest(a.avatar / "protocol.json"),
            "edits": digest(a.edits / "protocol.json"),
            "observations": digest(a.panels / "scores.csv"),
            "predictions": digest(a.edits / "local_results.csv"),
            "implementation": digest(Path(__file__)),
            "action_code": digest(
                Path(__file__).with_name("test_published_single_gather_edits.py")
            ),
            "settings": digest(a.config),
            "solver": digest(a.sim),
            "routes": digest(a.out / "routes.csv"),
            "texture": digest(a.texture),
            "body": av["body"],
        },
    )
    return routing, paths


def run(a):
    routes, paths = prepared(a)
    if a.prepare_only:
        return
    collider = native_avatar(a.body)
    outcomes = {}
    scores = []

    def simulate(p):
        if p not in outcomes:
            tracks, q = curves(p, 0, a, a.sim, False)
            metrics = {
                "completed": int(tracks is not None),
                "valid": 0,
                "cloth_pairs": None,
                "avatar_pairs": None,
                "inside_vertices": None,
                "static": None,
                "solver_self": None,
                "solver_body": None,
            }
            if tracks is not None:
                mesh = Path(read(p.parent / "0/drape.json")["final_mesh"])
                v, f = igl.read_triangle_mesh(str(mesh))
                labels = (
                    mesh.with_name(mesh.stem + "_segmentation.txt")
                    .read_text()
                    .splitlines()
                )
                contact, _ = inspect(v, f, labels, *collider)
                cloth = intersections(v, f)["triangle_pairs"]
                metrics.update(
                    valid=int(
                        clean(q)
                        and cloth == 0
                        and contact["avatar_pairs"] == contact["inside_vertices"] == 0
                    ),
                    cloth_pairs=cloth,
                    avatar_pairs=contact["avatar_pairs"],
                    inside_vertices=contact["inside_vertices"],
                    static=int(q["static"]),
                    solver_self=q["self_collisions"],
                    solver_body=q["body_collisions"],
                )
            outcomes[p] = (metrics, tracks)
            atomic_table(
                a.out / "assemblies.csv",
                [dict(cut=k.parent.name, **v[0]) for k, v in outcomes.items()],
            )
        return outcomes[p]

    for s in ("repair", "edit"):
        ref, truth = simulate(paths["source"][s])
        for r in routes:
            if s != r["step"]:
                continue
            obj, tracks = simulate(paths[r["changed"] + "_" + r["method"]][s])
            valid = int(ref["valid"] and obj["valid"])
            row = dict(
                **r,
                valid_reference=ref["valid"],
                valid_candidate=obj["valid"],
                valid_pair=valid,
            )
            for side in ("left", "right"):
                names = [side + "_sleeve_" + h for h in ("f", "b")]
                row[side + "_cap_mm"] = (
                    float(np.mean([curve_distance(tracks[k], truth[k]) for k in names]))
                    if valid
                    else None
                )
            scores.append(row)
            atomic_table(a.out / "scores.csv", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "clean",
        "dataset",
        "audit",
        "edits",
        "panels",
        "avatar",
        "system",
        "control",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--source-side", required=True, choices=("01", "10"))
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
