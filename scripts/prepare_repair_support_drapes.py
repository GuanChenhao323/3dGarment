"""Prepare paired native drapes for fixed displacements selected by two intent estimators."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from export_repair_spec import native_edges
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_localized_drape_cohort import link
from prepare_recovered_drapes import record_json
from score_drape_cohort import analyze_case, summarize
from score_repair_geometry import samples

METHODS = ("native", "raw", "generator", "named_edges")
GROUPS = ("newly_failed_equal", "newly_failed_gather", "retained_gather")


def prepare(a):
    spec = json.loads((a.support / "protocol.json").read_text())
    eligible = set(spec["ids"])
    original = json.loads((a.base / "selection.json").read_text())
    ids = (a.base / "ids.txt").read_text().splitlines()
    if (
        original["eligible"] != 500
        or len(set(ids)) != 36
        or [c["id"] for c in original["cases"]] != ids
        or any(c["group"] != "uniform_frozen_sparse" for c in original["cases"])
    ):
        raise ValueError("Unexpected original 3D cohort")
    kept = [k for k in ids if k + ":geo2con" in eligible]
    full = set(json.loads(a.roster.read_text())["ids"])
    source = selected_rows(a.damaged, None, full)
    ref = selected_rows(a.clean, None, full)
    if view_identity(source) != spec["damage"] or view_identity(ref) != spec["clean"]:
        raise ValueError("Different twin geometries from the archived mask comparison")
    masks = {
        name: selected_rows(p, None, full)
        for name, p in (("generator", a.generator), ("named_edges", a.named_edges))
    }
    for name, rows in masks.items():
        packed = [(gid, r["text"]) for gid, r in sorted(rows.items())]
        if (
            hashlib.sha256(json.dumps(packed).encode()).hexdigest()
            != spec["predictions"][name]
        ):
            raise ValueError("Different mask predictions")
    if (
        hashlib.sha256(a.weights.read_bytes()).hexdigest() != spec["weights"]
        or not kept
    ):
        raise ValueError("Unexpected model or empty cohort")
    models, _ = load(a.weights)
    sig = hashlib.sha256(a.config.read_bytes()).hexdigest()
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "roster.json",
        {"original": ids, "selected": kept, "config": sig, "weights": spec["weights"]},
    )
    id_file = a.out / "ids.txt"
    content = "".join(k + "\n" for k in kept)
    if id_file.exists() and id_file.read_text() != content:
        raise ValueError("Conflicting roster")
    if not id_file.exists():
        id_file.write_text(content)
    for gid in kept:
        rid = gid + ":geo2con"
        batch, body, sid = gid.split("__")
        name = sid + "_specification.json"
        native = a.dataset / batch / body / sid / name
        original_spec = json.loads(native.read_text())
        row, clean = source[rid], ref[rid]
        text = clean["messages"][-1]["content"][0]["text"]
        if row["messages"][-1] != clean["messages"][-1]:
            raise ValueError("Different program declarations")
        geo = json.loads(row["geometry_text"])
        raw, graph = decode(text, row["geometry_text"])
        pristine, _ = decode(text, clean["geometry_text"])
        ref_points = samples(pristine)
        raw_valid, _ = valid_seams(raw, graph)
        clean_valid, _ = valid_seams(pristine, graph)
        groups = []
        for k, cs in sorted(relations(text).items()):
            if (
                k not in clean_valid
                or len(cs) != 1
                or cs[0][0] not in ("seam_equal", "gather")
            ):
                continue
            if k not in raw_valid:
                tag = GROUPS[0 if cs[0][0] == "seam_equal" else 1]
            elif cs[0][0] == "gather":
                tag = GROUPS[2]
            else:
                continue
            groups.append([k, tag])
        case = a.out / sid
        case.mkdir(exist_ok=True)
        record_json(case / "groups.json", json.loads(json.dumps(groups)))
        link(a.base / sid / "raw", case / "raw")
        raw_path = case / "raw" / name
        spec_raw, _ = native_edges(original_spec, raw)
        if json.loads(raw_path.read_text()) != spec_raw:
            raise ValueError("Archived raw export differs")
        for arm, file in (("raw", raw_path), ("native", native)):
            old = a.base / "simulations" / sid / arm
            result = json.loads((old / "result.json").read_text())
            if result["protocol"] != {
                "id": gid,
                "arm": arm,
                "spec_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "config_sha256": sig,
            }:
                raise ValueError("Wrong archived native control")
            parent = a.out / "simulations" / sid
            parent.mkdir(exist_ok=True, parents=True)
            link(old, parent / arm)
        archived = json.loads(
            (
                a.support / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
            ).read_text()
        )
        for arm, rows in masks.items():
            flagged = implicated_edges(geo, relations(rows[rid]["text"]))
            q, details = proposed(raw, geo, {}, models, "geometry", flagged)
            mae = float(np.linalg.norm(samples(q) - ref_points, axis=1).mean())
            if abs(mae - archived["arms"][arm]["mae"]) > 1e-8:
                raise ValueError("2D intervention failed to reproduce")
            exported, err = native_edges(original_spec, q)
            d = case / arm
            d.mkdir(exist_ok=True)
            if exported == spec_raw:
                link(raw_path, d / name)
            else:
                record_json(d / name, exported)
            export = {
                "id": gid,
                "arm": arm,
                "mae": mae,
                "roundtrip_max_mm": err,
                **details,
            }
            record_json(d / "export.json", export)
            if exported == spec_raw:
                parent = a.out / "simulations" / sid
                archived_raw = json.loads((parent / "raw" / "result.json").read_text())
                result = {
                    **archived_raw,
                    "protocol": {**archived_raw["protocol"], "arm": arm},
                    "same_geometry_as": "raw",
                    "export": export,
                }
                output = parent / arm
                output.mkdir(exist_ok=True)
                path = output / "result.json"
                if path.exists():
                    if json.loads(path.read_text())["protocol"] != result["protocol"]:
                        raise ValueError("Conflicting archived raw-equivalent drape")
                else:
                    record_json(path, result)


def score(a):
    ids = json.loads((a.out / "roster.json").read_text())["selected"]
    if ids != (a.out / "ids.txt").read_text().splitlines():
        raise ValueError("Unexpected simulation roster")
    rows = []
    for gid in ids:
        sid = gid.split("__")[-1]
        groups = {
            pair(*k): tag
            for k, tag in json.loads((a.out / sid / "groups.json").read_text())
        }
        rows.append(analyze_case(a.out, a.dataset, gid, None, METHODS, groups))
    record_json(
        a.out / "metrics.json",
        {"cases": rows, "summary": summarize(rows, METHODS, GROUPS)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for cmd in ("prepare", "score"):
        c = sub.add_parser(cmd)
        keys = ["out", "dataset"]
        if cmd == "prepare":
            keys += [
                "support",
                "base",
                "clean",
                "damaged",
                "generator",
                "named-edges",
                "weights",
                "config",
                "roster",
            ]
        for n in keys:
            c.add_argument("--" + n, type=Path, required=True)
    args = p.parse_args()
    (prepare if args.action == "prepare" else score)(args)
