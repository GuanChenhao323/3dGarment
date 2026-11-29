"""Carry actual generator outputs through the paired endpoint repair and preservation tests."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from evaluate_contextual_seam_lengths import selected_rows
from learn_paired_panel_repairs import load
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, propose
from score_repair_geometry import samples
from summarize_endpoint_orientation import summarize


def run(a):
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    manifest = json.loads((a.inputs / "manifest.json").read_text())
    file = a.inputs / "inputs.jsonl"
    if hashlib.sha256(file.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Different frozen test inputs")
    entries = manifest["records"]
    ids = {x["id"] for x in entries}
    inputs, pred = (selected_rows(f, None, ids) for f in (file, a.predictions))
    roster = json.loads((a.study / "protocol.json").read_text())["ids"]
    clean = selected_rows(a.clean, None, set(roster))
    models, _ = load(a.weights)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "ids": roster,
            "inputs": manifest["sha256"],
            "weights": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
            "predictions": hashlib.sha256(a.predictions.read_bytes()).hexdigest(),
        },
    )
    by_case = {(e["base"], e["kind"], e["tip"]): e for e in entries}
    for base in roster:
        name = hashlib.sha256(base.encode()).hexdigest()[:16] + ".json"
        source = json.loads((a.study / name).read_text())
        t = clean[base]["messages"][-1]["content"][0]["text"]
        c, graph = decode(t, clean[base]["geometry_text"])
        ref = samples(c)
        cv, _ = valid_seams(c, graph)
        rows = []
        for prior in [None, *source["rows"]]:
            if prior and "skip" in prior:
                rows.append(prior)
                continue
            kind, tip = (
                (prior["kind"], prior["tip"]) if prior else ("clean", "identity")
            )
            e = by_case[base, kind, tip]
            geometry = inputs[e["id"]]["geometry_text"]
            if hashlib.sha256(geometry.encode()).hexdigest() != e["geometry_sha256"]:
                raise ValueError("Mismatch in geometry for model and repair")
            text = pred[e["id"]]["text"]
            try:
                labels = relations(text)
            except (ValueError, KeyError, TypeError, IndexError):
                labels = {}
            raw, _ = decode(t, geometry)
            before, _ = valid_seams(raw, graph)
            start = samples(raw)
            unchanged = np.linalg.norm(start - ref, axis=1) <= 1e-6
            seam = tuple(map(tuple, prior["pair"])) if prior else None
            row = (
                {k: v for k, v in prior.items() if k != "arms"}
                if prior
                else {"kind": kind, "tip": tip}
            )
            row["arms"] = {}
            for context in ("all", "target") if seam is not None else ("all",):
                opts = choices(
                    raw,
                    json.loads(geometry),
                    labels if context == "all" else {seam: labels.get(seam, [])},
                    models,
                    10,
                )
                for policy in ("prior", "either"):
                    q, bad = propose(raw, opts, policy)
                    valid, _ = valid_seams(q, graph)
                    err = np.linalg.norm(samples(q) - ref, axis=1)
                    row["arms"][context + "_" + policy] = {
                        "passed": seam in valid if seam else None,
                        "fallback": bad,
                        "lost": len(before - valid),
                        "lost_original": len((before & cv) - valid),
                        "untouched": int((err[unchanged] > 1).sum()),
                        "mae": float(err.mean()),
                    }
            row["empty_relations"] = not bool(labels)
            rows.append(row)
        record_json(a.out / name, {"id": base, "rows": rows})
    record_json(a.out / "summary.json", summarize(a.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "predictions", "study", "clean", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
