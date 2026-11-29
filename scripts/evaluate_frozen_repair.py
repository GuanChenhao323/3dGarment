"""Evaluate completed official decoder outputs with the fixed repair and donor-selection rules."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, guarded_proposal
from repair_with_contextual_amounts import repair_from_peer_amount
from route_gather_donor import moving_fraction
from score_repair_geometry import samples


def load_completed(folder):
    if not (folder / "complete").is_file():
        raise ValueError("Official decoder output is incomplete")
    meta = json.loads((folder / "batch_protocol.json").read_text())
    ids = meta["ids"]
    report = json.loads((folder / "summary.json").read_text())
    if (
        len(ids) != 500
        or len(set(ids)) != 500
        or report["n"] != 500
        or report["adapter"] != meta["adapter"]
        or report["records"] != meta["records"]
    ):
        raise ValueError("Incomplete or mismatched decoder protocol")
    raw = folder / "raw.jsonl"
    preds = [json.loads(v) for v in raw.read_text().splitlines()]
    if [p["id"] for p in preds] != ids:
        raise ValueError("Prediction IDs are not the full official roster in order")
    return meta, {p["id"]: p for p in preds}


def run(a):
    meta, pred = load_completed(a.decoded)
    cm, _ = load_completed(a.clean_decoded)
    if (
        meta["ids"] != cm["ids"]
        or meta["revision"] != cm["revision"]
        or meta["config_sha256"] != cm["config_sha256"]
    ):
        raise ValueError("Different frozen cohort, revision, or decoding configuration")
    ids = set(meta["ids"])
    clean = selected_rows(cm["records"], None, ids)
    data = selected_rows(meta["records"], None, ids)
    named = selected_rows(a.named, None, ids)
    if json.loads(a.named_source.read_text()) != view_identity(data):
        raise ValueError("Named-edge estimates are from a different geometry")
    roster = json.loads(a.repair_roster.read_text())["ids"]
    if not set(roster) <= ids or len(roster) != len(set(roster)):
        raise ValueError("Repair roster differs from official validation")
    models, training = load(a.weights)
    calibration = json.loads(a.calibration.read_text())
    exclusions = set(training["designs"]) | {r["design"] for r in calibration["rows"]}
    if any(r["design_id"] in exclusions for r in clean.values()):
        raise ValueError("Overlapping training and validation designs")
    digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "ids": roster,
        "clean": view_identity(clean),
        "damage": view_identity(data),
        "weights": digest(a.weights),
        "decoder": digest(a.decoded / "batch_protocol.json"),
        "predictions": digest(a.decoded / "raw.jsonl"),
        "adapter": meta["adapter_sha256"],
        "named": digest(a.named),
        "calibration": digest(a.calibration),
        "source": digest(Path(__file__)),
    }
    record_json(a.out / "protocol.json", protocol)
    for rid in roster[: a.limit]:
        path = a.out / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
        if path.exists():
            continue
        c, d = clean[rid], data[rid]
        if c["messages"][-1] != d["messages"][-1]:
            raise ValueError("Different reference program")
        target = c["messages"][-1]["content"][0]["text"]
        truth = relations(target)
        original, oracle = decode(target, c["geometry_text"])
        raw, _ = decode(target, d["geometry_text"])
        pristine, _ = valid_seams(original, oracle)
        before, _ = valid_seams(raw, oracle)
        broken = {
            k: {
                e
                for e in pristine - before
                if len(truth.get(e, [])) == 1 and truth[e][0][0] == k
            }
            for k in ("gather", "seam_equal")
        }
        xy = samples(original)
        start = samples(raw)
        untouched = np.linalg.norm(xy - start, axis=1) <= 1e-6
        obj = json.loads(d["geometry_text"])
        risk = moving_fraction(obj, models)
        route = risk is not None and risk <= calibration["threshold"]
        length = {
            pair(a, b): [length_relation(a, b, x, y)]
            for a, b, _, x, y in obj["stitches"]
        }
        arms = {}
        parse = {}
        for provider in ("generator", "named", "length"):
            if provider == "length":
                labels = length
            else:
                try:
                    labels = relations(
                        (pred if provider == "generator" else named)[rid]["text"]
                    )
                    parse[provider] = True
                except (KeyError, ValueError, TypeError, IndexError):
                    labels = {}
                    parse[provider] = False
            old, _ = proposed(
                raw, obj, {}, models, "geometry", implicated_edges(obj, labels)
            )
            variants = {"old": old}
            if np.linalg.norm(samples(old) - start, axis=1).max() > 1:
                g, _ = guarded_proposal(
                    raw,
                    choices(raw, obj, labels, models, 10, with_keys=True),
                    labels,
                    True,
                )
                variants["switch"] = g
                variants["conditional"] = (
                    repair_from_peer_amount(
                        raw, obj, labels, models, old, "quieter_peer"
                    )
                    if route
                    else g
                )
            else:
                variants.update(switch=old, conditional=old)
            for name, q in variants.items():
                valid, _ = valid_seams(q, oracle)
                err = np.linalg.norm(samples(q) - xy, axis=1)
                arms[provider + "_" + name] = {
                    "lost": len(before - valid),
                    "mae": float(err.mean()),
                    "untouched_over_1mm": int((err[untouched] > 1).sum()),
                    "recovered": {k: len(v & valid) for k, v in broken.items()},
                }
        record_json(
            path,
            {
                "id": rid,
                "broken": {k: len(v) for k, v in broken.items()},
                "arms": arms,
                "risk": risk,
                "parse": parse,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "decoded",
        "clean-decoded",
        "weights",
        "repair-roster",
        "calibration",
        "named",
        "named-source",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
