"""Activate endpoint repair only when the original repair proposes a visible boundary change."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import implicated_edges, load, proposed
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples
from sewable.gen.schema import schema_violations, text_to_pattern


def displacement(geometry, text, models):
    geo = json.loads(geometry)
    neutral = {"constraints": [["seam_equal", a, b] for a, b, *_ in geo["stitches"]]}
    raw, _, issues = text_to_pattern(json.dumps(neutral), geometry_text=geometry)
    if schema_violations(issues):
        raise ValueError("Invalid observed pattern")
    old, _ = proposed(
        raw, geo, {}, models, "geometry", implicated_edges(geo, relations(text))
    )
    return np.linalg.norm(samples(old) - samples(raw), axis=1)


def run(a):
    gp = json.loads((a.guarded / "protocol.json").read_text())
    hp = json.loads((a.hard / "protocol.json").read_text())
    keys = ("clean", "damage", "weights")
    if (
        any(gp[k] != hp[k] for k in keys)
        or sorted(gp["ids"]) != sorted(hp["ids"])
        or gp["predictions"] != hp["predictions"]["generator"]
    ):
        raise ValueError("Unmatched repair arms")
    full = set(json.loads(a.roster.read_text())["ids"])
    data, pred = (selected_rows(f, None, full) for f in (a.damaged, a.predictions))
    identity = hashlib.sha256(
        json.dumps([(k, r["text"]) for k, r in sorted(pred.items())]).encode()
    ).hexdigest()
    if (
        view_identity(data) != gp["damage"]
        or identity != gp["predictions"]
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != gp["weights"]
    ):
        raise ValueError("Frozen input mismatch")
    models, _ = load(a.weights)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            **gp,
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "threshold_mm": 1.0,
            "treated_arm": a.arm,
        },
    )
    for rid in gp["ids"][: a.limit]:
        f = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        if (a.out / f).exists():
            continue
        g, h = (json.loads((p / f).read_text()) for p in (a.guarded, a.hard))
        if g["id"] != rid or h["id"] != rid or g["broken"] != h["broken"]:
            raise ValueError("Unmatched program outcomes")
        old, raw, new = (
            h["arms"]["generator"],
            h["arms"]["raw"],
            g["arms"][a.arm],
        )
        step = displacement(data[rid]["geometry_text"], pred[rid]["text"], models)
        if gp["clean"] == gp["damage"] and (
            int((step > 1).sum()) != old["untouched_over_1mm"]
            or not np.isclose(step.mean(), old["mae"])
        ):
            raise ValueError(
                "Observed trigger differs from archived clean mask movement"
            )
        active = bool(step.max() > 1.0)
        record_json(
            a.out / f,
            {
                "id": rid,
                "broken": g["broken"],
                "peak_mm": float(step.max()),
                "active": active,
                "arms": {
                    "old": old,
                    "guarded": new,
                    "otherwise_old": new if active else old,
                    "otherwise_raw": new if active else raw,
                },
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("guarded", "hard", "roster", "damaged", "predictions", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--arm", default="generator_guarded_positive")
    run(p.parse_args())
